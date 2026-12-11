# DeepSeek Flash（low）四域摸底代码审核

本轮只做代码审核、断网预检和 CPU 单测。四域共 80 道固定训练题，正式发送需要复审放行。

| 检查项 | 实现与验证 |
|---|---|
| 题单 | 从签名的 `graft_train` 按种子 19 抽取 Base 合法计划。TACO、MuSiQue、DAPO、LogiQA 各 20 道。单测限制只能打开三份训练输入及抽中的 80 份训练计划。 |
| 对照 | 复用冻结计划、原本地前序结果和 Step 2 的 `SYSTEM[domain]`。逐题核对重建的末步 messages、token 上限和历史 Last-GLM 完全相同。 |
| 接口 | 固定 `deepinfer/deepseek-flash`，五字段为 `model, messages, temperature, max_tokens, reasoning_effort`。温度 0.2，推理档位 low，TACO 6144，其余 4096。网关地址通过指纹校验，鉴权只在正式模式从现有配置读取。 |
| 预算 | 固定 80 个请求键，并发最多 4。SQLite 在每次 POST 前原子预留，含重试总上限 96。429、502、503、504 按 5／15／30／60 秒退避。未知是否已发送的尝试保留预留，重启后跳过。 |
| 异常 | 内容审核 400 记错误码并缓存为 0 分。协议、模型或鉴权类错误停止后续发送。空正文且推理非空时记录 `reasoning_only`、结束原因和 0 分。其他失败保留缺失状态与 HTTP 审计。日志和结果汇总仅保存安全的元数据。 |
| 缓存 | `deepseek_flash_cache.sqlite` 按题、冻结末步、原判分器、网关身份及完整请求内容寻址。已收到的响应先写缓存再评分。未来全量采集若维持同一协议，可从此库按键直接复用 `replies`；扩采应使用独立的预算账本。 |
| 判分 | 沿用 `grade_with_original`。TACO 使用原 chroot、seccomp 与资源上限，合成正确、错误程序分别得 1、0。 |
| 产物 | `results.json` 按总体和四域输出同题准确率、救回、损伤、两专家并集和独有答对，以及耗时、token、结束原因、报错和重试统计。历史 Base 与 GLM 缓存未保留耗时，缺失统计以 `observed_n=0` 表示。部分完成时并列计划题数和实际配对题数。 |

断网预检锁定的请求集合 SHA-256 为 `492d9e319350012c57cd2415f8f75524da3a471659ea7166a554a907bf1e0f09`。独立运行目录为 `/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/deepseek-flash-probe-HyMI7mZ0`。审核包包含 [源程序](<deepseek_flash_probe.py>)、[CPU 测试](<test_deepseek_flash_probe.py>)、[单测日志](<unit-tests.log>)、[冻结输入预检](<input-audit.json>)、[TACO 沙箱检查](<sandbox-smoke.log>) 和 [SHA-256 清单](<SHA256.json>)。
