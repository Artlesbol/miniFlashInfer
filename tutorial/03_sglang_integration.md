# 3. 接入 SGLang

## 接口映射

`MiniFlashInferAttnBackend` 实现 SGLang `AttentionBackend` 的三个关键生命周期入口：

- `init_forward_metadata`：decode 或 extend 前准备 packed-query metadata；
- `forward_extend`：可选写入 K/V，然后运行 causal paged attention；
- `forward_decode`：写入当前 K/V，然后运行单步 paged attention。

adapter 从 `token_to_kv_pool` 获取每层 K/V buffer，从 `req_to_token_pool` 获取逻辑到
物理地址映射；算子本身不依赖 scheduler 对象。代码在
`mini_flashinfer/sglang_backend.py`。

## SGLang 的最小修改

持久化补丁 `patches/sglang-mini-flashinfer.patch` 只做两件事：

1. 在 attention backend registry 注册 `mini_flashinfer`，按需 import adapter；
2. 把该名字加入 `--attention-backend` 的合法选项。

```bash
./scripts/apply_sglang_patch.sh
```

模型图、scheduler、cache pool、采样器和 server 均未修改。补丁刻意不把实现复制进
SGLang 源码，方便分别阅读“serving interface”和“operator library”。

## 启动要求

教学 backend 必须使用：

```text
--attention-backend mini_flashinfer
--page-size 1
--disable-cuda-graph
```

端到端 benchmark 还关闭 radix cache、overlap schedule 和 chunked prefill，以避免
调度状态、前缀命中或动态 chunk 改变两组工作的 token 数。FlashInfer 对照组也使用
完全相同的开关。

## 两个模型

Qwen3-0.6B 可直接使用 Hugging Face id `Qwen/Qwen3-0.6B`。Llama 需要已有访问权限
和权重；本次 A100 容器使用 `/models/Llama-3.1-8B-Instruct`。两者均以 BF16、TP=1、
page size 1 运行。若换模型，应先确认它没有 v0.2 明确拒绝的 MLA、sliding window
或 encoder-decoder attention。
