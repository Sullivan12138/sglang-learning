## scheduler.py
主体是一个Scheduler类，可以把它当成一个每轮都重新决定 GPU 要算什么的循环。它持有请求队列、运行批次和 KV 缓存相关状态，调用调度策略选请求，调用 worker 跑模型，再把结果交给后处理组件。

| 优先级 | 文件 | 重点看什么 |
|---|---|---|
| **P0 · 1** | [`scheduler.py`](/Users/tw/Documents/项目/sglang/python/sglang/srt/managers/scheduler.py:2230) | 从 `event_loop_normal()` 入手，再跳到 `get_next_batch_to_run()`。盯住 `waiting_queue`、`running_batch`、`last_batch`，看每轮如何接收新请求、选择 Prefill 或 Decode，以及推进已有请求。 |
| **P0 · 2** | [`schedule_policy.py`](/Users/tw/Documents/项目/sglang/python/sglang/srt/managers/schedule_policy.py:277) | 先看 `calc_priority()`，再看 `PrefillAdder`。前者回答**谁排在前面**，后者回答**这一轮谁能进批次**。重点看前缀缓存命中、token 预算和 chunked prefill 怎样影响接纳。 |
| **P0 · 3** | [`schedule_batch.py`](/Users/tw/Documents/项目/sglang/python/sglang/srt/managers/schedule_batch.py:2007) | 只追 `Req` 和 `ScheduleBatch` 的关键状态。看 Prefill 和 Decode 分别准备什么，批次如何合并、过滤，以及请求被撤回时怎么处理。 |
| **P0 · 4** | [`batch_result_processor.py`](/Users/tw/Documents/项目/sglang/python/sglang/srt/managers/scheduler_components/batch_result_processor.py:395) | 对照 `process_batch_result_prefill()` 和 `process_batch_result_decode()`。看一轮执行后如何提交 token、判断结束、更新请求状态。到这里，调度循环就能串起来了。 |
| **P1 · 5** | [`request_retirer.py`](/Users/tw/Documents/项目/sglang/python/sglang/srt/managers/scheduler_components/request_retirer.py:32) | 对照 `release()` 和 `retract()`，理解**生成结束后的资源释放**和**资源紧张时暂停请求以便后续恢复**分别怎么做。 |
| **P1 · 6** | [`tp_worker.py`](/Users/tw/Documents/项目/sglang/python/sglang/srt/managers/tp_worker.py:624) | 看 `forward_batch_generation()`，理解 `ScheduleBatch` 怎么变成 `ForwardBatch`，以及 Scheduler 从执行侧拿回什么。读到 `ModelRunner` 的调用边界即可。 |

### Foundry
Foundry 是一个开源的 CUDA Graph 持久化工具。SGLang 把它作为可选依赖，用来缩短推理服务的冷启动时间。
拿 Decode 举例：模型每生成一步，都要执行一组 GPU 操作。SGLang 可以在启动时为不同的 batch size 捕获这组操作，运行时直接重放对应的 CUDA Graph，减少 CPU 逐个提交 GPU 操作的开销。捕获本身需要时间，而服务重启后通常要重新捕获。
Foundry 做的就是把捕获好的图、图引用的显存布局以及用到的 GPU 内核保存到磁盘。下次用兼容配置启动时，可以从归档重建这些图，省去重新捕获的时间。

Optional[int] 是 Python 的类型标注，表示这个值可以是整数，也可以是 None。它等价于 int | None。

Python 标准库 multiprocessing，用于启动多进程，用法是`mp.Processing(target=xxx, args=args)`，这里的xxx是子进程要执行的函数体的函数名，这里函数作为函数对象传入

world rank: 全局rank。
每个模型权重有独立的WORLD，也就是说普通DP每个dp rank有自己的一套world rank。其他tp, pp这些的会有不同的world rank。每个world rank一个子进程，所以子进程启动时传入world rank和dp rank。world rank由tp rank和pp rank计算得到。

链路追踪(tracing)可以把一个请求经历的阶段串成时间线，方便你查看它在哪个阶段等了多久、由哪个 Scheduler 处理。

EP支持扩容，就是说我可以前面只有tp4,后面也是ep4，但我后面可以把ep改成ep8，不过相应要把前面加入DPA=2，这就叫elastic ep。

opt-in: 需要主动开启

FPM 是 Forward Pass Metrics（前向计算指标）。启用后，Scheduler 会记录每轮模型前向的指标，并通过一个后台线程用 ZMQ 发布。ZMQ 是 ZeroMQ 的缩写，是一个收发消息的库。 两个进程可以各自创建一个 ZeroMQ socket，通过它传递消息。Python 里通常用 pyzmq，导入时写 import zmq。

MLX 是 Apple 为 Apple Silicon 开发的机器学习框架。

[`event_loop_normal()` (line 2230)](/Users/tw/Documents/项目/sglang/python/sglang/srt/managers/scheduler.py:2230) 是 Scheduler 的普通调度循环。它每轮先接收请求，再决定 GPU 下一步算什么，最后处理这一批的结果。 这里的「一轮」是一次调度迭代，一条生成请求通常会经历很多轮。它跑一个循环，每次循环就是一次迭代，就是一轮请求生成，每次循环的时候会调用get_next_batch_to_run函数，这个函数根据running batch(即跨轮保存的batch)和last batch(上一轮的batch)生成这一轮要计算的batch和新的running batch。一轮调度可以让 Prefill 请求处理一段 prompt，让普通 Decode 请求各生成 1 个新 token。running_batch 的作用是跨轮记住哪些请求还要继续生成，让 Scheduler 可以随时插入新的 Prefill，同时保留已有请求的 Decode 进度。请求做完 Prefill、进入 running_batch 后，只要还需要生成，就会留在里面等待后续 Decode。还在执行prefill的请求则是用chunked_req跟踪。

### get_next_batch_to_run()函数
函数开头先处理待处理的分块请求取消和 HiCache 事件。接下来，普通路径会查看 last_batch。如果它是 extend 批次，也就是处理过一段输入的批次，函数会筛出可以进入后续 Decode 的请求，合并到 running_batch。

SGLang优先构造prefill batch。它为什么要分running batch和batch_to_run，本质上还是为了尽可能先构造prefill batch，prefill batch构造不出来了才从running batch中选择请求去构造batch。

普通调度路径里，prompt 还没 Prefill 完的请求会由 chunked_req 单独跟踪，等后续轮次继续做 Prefill。

比如 B 的 prompt 分成 3 块：
1. 第一块算完后，B 会出现在 last_batch（上一轮执行的批次）里。
2. 下一轮规划时，Scheduler 发现 B 仍是 chunked_req，就把它排除在合并到 running_batch 的名单之外。第二块算完也是一样。
3. 第三块算完后，如果 B 还需要继续生成，下一轮规划才会把它合并进 running_batch，让它参与后续 Decode

每一轮可以选择只执行prefill，也可以选择只执行decode，或者混合执行二者。一轮调度可以让 Prefill 请求处理一段 prompt，让普通 Decode 请求各生成 1 个新 token。代码里，先尝试组 Prefill，组不出来再尝试 Decode；混合发生在构建 Prefill 批次时，由 mix_with_running() 把 Decode 请求加进去。如果两边都没有可运行的请求，普通循环就走 on_idle()。

```
staged = []
if self.dllm_config is not None:
    # Read before the merge below empties last_batch.
    staged = self.dllm_manager.staged_reqs(last_batch)

# Merge the prefill batch into the running batch
reqs_to_exclude = set(staged)
for req in staged:
    self.finish_dllm_forward(req)
```

这段代码在下一轮选批之前，找出上一轮跑过、但仍由 dLLM 调度器跟踪的请求，并处理它们上一轮留下的 KV 缓存。dLLM 指扩散式语言模型。这里的 staged 具体指同时出现在 last_batch.reqs 和 dLLM 自己的 waiting_queue 里的请求。例如，上一轮跑了 A 和 B，但 B 已经结束，只有 A 还在 dLLM 的队列里，那么 staged 就是 [A]。注释说要提前读取，是因为下面的批次处理会修改 last_batch，到那时再查就可能找不到 A 了。

reqs_to_exclude 把 A 标记为跳过普通的 last_batch → running_batch 合并，让它继续走 dLLM 自己的调度流程。因为 running_batch 主要服务于普通自回归 Decode，而 dLLM 用自己的队列按生成阶段重新组批。
finish_dllm_forward(A) 收尾的是 A 上一轮的那一块的前向计算。它按当前阶段保存可复用的 KV 或上下文。跑这个函数是因为某些模式下，如果当前生成块还没完成，它会先返回，等后续轮次再处理。A 仍然可以继续生成。 



```
if self.chunked_req is not None:
    # Move the chunked request out of the batch so that we can merge
    # only finished requests to running_batch.
    reqs_to_exclude.add(self.chunked_req)

    # A parked chunk (add_chunked_req found no budget) leaves extend_end
    # at prefix_len: it computed no new KV, so nothing to stash.
    if self.chunked_req.extend_end > self.chunked_req.prefix_len:
        self.stash_chunked_request(self.chunked_req)

```
这段在下一轮选批前，处理 prompt 还没 Prefill 完的请求。它做两件事。
1. 暂时排除在 running_batch 之外。 self.chunked_req 指还要继续分块做 Prefill 的请求。`reqs_to_exclude.add(...)` 先把它记进排除集合，后面合并 last_batch 时才会用这个集合把它筛掉。注释里的 finished requests 指 已经做完 Prefill、可以进入 Decode 的请求。
2. 保存上一轮新算出的 KV（如果有）。 prefix_len 是上一轮的起点，`extend_end` 是上一轮终点。如果 extend_end > prefix_len，就调用 stash_chunked_request()，相当于把上一轮新算出的kv持久化成prefix cache，让下一块能复用这段 KV。但是也有可能上一轮没有预算，此时chunk 就是被暂时搁置状态（parked），两者就相等，也就没有新 KV 可存，那么这里就不存。

请注意，第 N 轮算出的未完成 Prefill chunk，会在第 N+1 轮选批时调用 stash_chunked_request() 做 checkpoint。这样做是为了overlap，即我们会在算第N轮的同时先启动N+1轮，启动好了之后正好去持久化第N轮算完的kv。

parked: 暂时搁置的。

stash: 先存起来，之后再用

并且同一个 Scheduler 同时只保留一个「已经开始分块 Prefill、还没做完」的请求。这是强制性的。在正常的prefill batch里，只有一个这样的请求，其他的prefill请求相当于是短请求，即其只有这一块，可以在这一轮就全部做完。如果全是长请求，不会自动开启混合模式（batch里有prefill和decode），混合模式只能手动指定。此时，这里一个prefill batch里只有一条请求。


```
# HiSparse has its own prefill-to-decode transition; skip last_batch merge.
if self.enable_hisparse:
    ready_reqs = self.hisparse_coordinator.move_ready_reqs(self.running_reqs)
    if len(ready_reqs) > 0:
        new_batch = self._build_hisparse_decode_batch(ready_reqs)
        if running_batch.is_empty():
            running_batch = new_batch
        else:
            running_batch.merge_batch(new_batch)
        running_batch.hisparse_coordinator = self.hisparse_coordinator
    # Reset batch_is_full so the scheduler can schedule more prefills.
    running_batch.batch_is_full = False
```

HiSparse在处理last_batch时，等 Prefill 产生的 KV 缓存拷贝到主机内存后，请求才可以加入 Decode 批次。

```
if (
    not self.enable_hisparse
    and last_batch
    and last_batch.forward_mode.is_extend()
):
    if last_batch.chunked_req is not None:
        # In the context pipeline parallelism, after the last chunk, the current microbatch still track outdated chunked_req.
        # We need to discard it.
        reqs_to_exclude.add(last_batch.chunked_req)

    if self.dllm_config is not None and last_batch.reqs:
        reqs_to_exclude.update(last_batch.reqs)

    # Filter batch
    last_bs = last_batch.batch_size()
    last_batch.filter_batch(reqs_to_exclude=list(reqs_to_exclude))
    if last_batch.batch_size() < last_bs:
        running_batch.batch_is_full = False

    # Merge the new batch into the running batch. A running batch that
    # DP attention converted to extend is last_batch itself: filtered
    # in place above, nothing to merge.
    if not last_batch.is_empty() and last_batch is not running_batch:
        # Its prefills start running at the merge; its mixed decode rows
        # are running already.
        move(
            [req for req in last_batch.reqs if req not in self.running_reqs],
            self.running_reqs,
        )
        if running_batch.is_empty():
            running_batch = last_batch
        else:
            # Merge running_batch with prefill batch
            running_batch.merge_batch(last_batch)
```

这里上一轮如果全是prefill请求或者是prefill和decode混合请求，那就是extend模式，如果全是decode请求那就不是。

这里又做了一次排除chunked_req和dllm请求，这是因为pp时前面的排除可能有请求没有排除掉。

每个 PP rank 上的 Scheduler 都有一套槽位，每个槽位各自保存自己的 last_batch