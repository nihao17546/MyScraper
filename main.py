import argparse
import asyncio
import scrape
import brain

# 可修改配置
KEYWORD = "羽毛球鞋" # 搜索关键词[***脚本参数***]
MAX_ITEMS = 50 # 最大爬取数量[***内部配置***]
HEADLESS = True # 是否无头模式[***内部配置***]
MAX_CONCURRENCY = 2 # 并行抓取关键词数量上限[***内部配置***]
MAX_PROMPT_TOKENS = 250000 # 大模型输入预算上限[***内部配置***]
ANALYZE_MAX_CONCURRENCY = 4 # 关键词级分析并发上限[***内部配置***]

# 常量
DATA_PATH = "data/" # 数据保存路径

async def _scrape_keywords_parallel(
    keywords: list[str],
    max_items: int,
    headless: bool,
    max_concurrency: int = MAX_CONCURRENCY,
) -> tuple[list[str], list[str]]:
    '''
    并行抓取关键词（带并发上限）
    Args:
        keywords: 关键词列表
        max_items: 每个关键词最大抓取数量
        headless: 是否无头模式
        max_concurrency: 最大并发数
    Returns:
        tuple[list[str], list[str]]: (成功路径列表, 失败关键词列表)
    '''
    semaphore = asyncio.Semaphore(max_concurrency)
    success_paths: list[str | None] = [None] * len(keywords)
    failed_keywords: list[str] = []

    async def _run_one(idx: int, kw: str):
        async with semaphore:
            print(f"\n>>>开始爬取关键词: {kw}, 最大爬取数量: {max_items}")
            try:
                path = await scrape.scrape_xhs(kw, max_items, headless)
                success_paths[idx] = path
            except Exception as exc:
                failed_keywords.append(kw)
                print(f"[WARN] 关键词抓取失败: {kw}, err={exc}")

    await asyncio.gather(*[_run_one(i, kw) for i, kw in enumerate(keywords)])
    return [p for p in success_paths if p], failed_keywords


async def _scrape_keywords_parallel_with_index(
    keywords: list[str],
    max_items: int,
    headless: bool,
    max_concurrency: int = MAX_CONCURRENCY,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    '''
    并行抓取关键词（带并发上限），并保留“输入索引 -> 抓取结果”的映射。
    该结构可避免重复关键词场景下的对齐歧义。
    Args:
        keywords: 关键词列表
        max_items: 每个关键词最大抓取数量
        headless: 是否无头模式
        max_concurrency: 最大并发数
    Returns:
        tuple[list[tuple[int, str]], list[tuple[int, str]]]:
            (成功列表[(idx, path)], 失败列表[(idx, keyword)])
    '''
    semaphore = asyncio.Semaphore(max_concurrency)
    success_paths: list[str | None] = [None] * len(keywords)
    failed_rows: list[tuple[int, str]] = []

    async def _run_one(idx: int, kw: str):
        async with semaphore:
            print(f"\n>>>开始爬取关键词: {kw}, 最大爬取数量: {max_items}")
            try:
                path = await scrape.scrape_xhs(kw, max_items, headless)
                success_paths[idx] = path
            except Exception as exc:
                failed_rows.append((idx, kw))
                print(f"[WARN] 关键词抓取失败: {kw}, idx={idx}, err={exc}")

    await asyncio.gather(*[_run_one(i, kw) for i, kw in enumerate(keywords)])
    success_rows = [(idx, path) for idx, path in enumerate(success_paths) if path]
    return success_rows, failed_rows


def _inject_manual_review_signal(
    scored_keywords: list[dict],
    failed_indexes: set[int] | None = None,
    reason_prefix: str = "深验阶段抓取失败",
) -> list[dict]:
    '''
    为指定关键词注入“需人工复核”信号。
    做法：将置信度压低到 <=0.2，并追加说明文案，触发下游风险标记。
    Args:
        scored_keywords: 快筛结果
        failed_indexes: 需要降级的索引集合；None 表示全部降级
        reason_prefix: 降级原因前缀
    Returns:
        list[dict]: 注入人工复核信号后的快筛结果
    '''
    degraded_rows: list[dict] = []
    for idx, item in enumerate(scored_keywords):
        row = dict(item) if isinstance(item, dict) else {}
        # 仅对命中索引降级，避免“部分失败”时把成功项也误伤。
        if failed_indexes is not None and idx not in failed_indexes:
            degraded_rows.append(row)
            continue
        try:
            confidence = float(row.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        # build_exploration_decision_report 中 confidence < 0.3 会自动打 need_manual_review。
        row["confidence"] = min(confidence, 0.2)
        reason = str(row.get("decision_reason", "")).strip()
        suffix = f"{reason_prefix}，需人工复核。"
        row["decision_reason"] = f"{reason} {suffix}".strip()
        degraded_rows.append(row)
    return degraded_rows


def run_pipeline(keyword: str) -> str:
    '''
    执行完整抓取与分析流程
    Args:
        keyword: 原始关键词
    Returns:
        str: 合并后的数据路径
    '''
    # 1. 派生关键词
    print(f">>>原始关键词: {keyword}")
    derived = brain.generate_keywords(keyword)
    all_keywords = derived
    print(f">>>全部关键词: {all_keywords}")

    # 2. 并发前统一登录预检
    print(f">>>开始登录预检")
    asyncio.run(scrape.ensure_login_ready(headless=False))
    print(f">>>登录预检完成")

    # 3. 并行抓取每个关键词（带并发上限）
    saved_paths, failed_keywords = asyncio.run(
        _scrape_keywords_parallel(
            all_keywords,
            MAX_ITEMS,
            HEADLESS,
            MAX_CONCURRENCY if MAX_CONCURRENCY <= len(all_keywords) else len(all_keywords),
        )
    )
    if failed_keywords:
        print(f">>>以下关键词抓取失败（已跳过）: {failed_keywords}")
    if not saved_paths:
        raise RuntimeError("所有关键词抓取均失败，无法进入合并与分析阶段。")

    active_keywords = [kw for kw in all_keywords if kw not in failed_keywords][:len(saved_paths)]
    if len(active_keywords) != len(saved_paths):
        raise RuntimeError("成功抓取文件与关键词无法正确对齐，无法进入分析阶段。")

    # 4. 抓取完成后统一分析（关键词内分批 -> 跨关键词全局归并）
    report_json = brain.analyze_data_multi_stage(
        keyword_paths=saved_paths,
        keywords=active_keywords,
        max_prompt_tokens=MAX_PROMPT_TOKENS,
        analyze_max_concurrency=ANALYZE_MAX_CONCURRENCY,
    )
    report_path = brain.save_global_report(report_json, stem=keyword)
    print(f">>>全局分析完成，报告输出: {report_path}")
    return report_path


def run_explore_pipeline(seed: str) -> str:
    '''
    explore 模式两阶段流程：
    1) 候选词生成 + 快筛抓取与排序
    2) TopN 深验抓取 + 多阶段分析 + 决策报告
    Args:
        seed: 探索模式输入种子词
    Returns:
        str: 分析报告路径
    '''
    print(f">>>探索种子词: {seed}")

    # 第一步：生成开放探索候选词，作为快筛输入池。
    candidates = brain.generate_candidate_keywords_open_world(seed)
    if not candidates:
        raise RuntimeError("候选关键词为空，无法进入探索流程。")
    print(f">>>候选关键词数量: {len(candidates)}")

    # 并行抓取前统一做一次登录预检，避免后续批量任务重复拉起登录流程。
    print(">>>开始登录预检")
    asyncio.run(scrape.ensure_login_ready(headless=False))
    print(">>>登录预检完成")

    # 第二步：快筛抓取（每词最多 30 条），用于快速评估与排序。
    quick_successes, quick_failed = asyncio.run(
        _scrape_keywords_parallel_with_index(
            candidates,
            30,
            HEADLESS,
            MAX_CONCURRENCY if MAX_CONCURRENCY <= len(candidates) else len(candidates),
        )
    )
    if quick_failed:
        print(f">>>快筛阶段抓取失败关键词（已跳过）: {[kw for _, kw in quick_failed]}")
    if not quick_successes:
        raise RuntimeError("快筛阶段全部抓取失败，无法继续探索流程。")

    # 用输入索引回填关键词，保证与抓取路径一一对应（即使关键词重复也不受影响）。
    quick_keywords = [candidates[idx] for idx, _ in quick_successes]
    quick_paths = [path for _, path in quick_successes]

    quick_scores = brain.build_quick_screen_scores(
        keywords=quick_keywords,
        keyword_paths=quick_paths,
    )
    top_scored = brain.pick_top_keywords_by_score(
        scored_keywords=quick_scores,
        top_n=10,
    )
    # 仅保留可用于检索的有效关键词项，并保持与 top_scored 的顺序一致。
    top_scored_rows = [
        dict(item)
        for item in top_scored
        if isinstance(item, dict) and str(item.get("keyword", "")).strip()
    ]
    top_keywords = [str(item.get("keyword", "")).strip() for item in top_scored_rows]
    if not top_keywords:
        raise RuntimeError("快筛评分结果为空，无法进入深验阶段。")
    print(f">>>进入深验关键词数量: {len(top_keywords)}")

    # 第三步：深验抓取（每词最多 150 条），为最终多阶段分析提供更充分样本。
    deep_successes, deep_failed = asyncio.run(
        _scrape_keywords_parallel_with_index(
            top_keywords,
            150,
            HEADLESS,
            MAX_CONCURRENCY if MAX_CONCURRENCY <= len(top_keywords) else len(top_keywords),
        )
    )
    if deep_failed:
        print(f">>>深验阶段抓取失败关键词（已跳过）: {[kw for _, kw in deep_failed]}")

    deep_paths = [path for _, path in deep_successes]
    deep_keywords = [top_keywords[idx] for idx, _ in deep_successes]
    deep_failed_indexes = {idx for idx, _ in deep_failed}
    degrade_due_to_deep_fail = not deep_paths
    if degrade_due_to_deep_fail:
        print(">>>深验阶段全部失败，降级为快筛决策并标记人工复核")
        deep_report = {}
        scored_for_decision = _inject_manual_review_signal(
            top_scored_rows,
            reason_prefix="深验阶段全部抓取失败",
        )
    else:
        try:
            deep_report = brain.analyze_data_multi_stage(
                keyword_paths=deep_paths,
                keywords=deep_keywords,
                max_prompt_tokens=MAX_PROMPT_TOKENS,
                analyze_max_concurrency=ANALYZE_MAX_CONCURRENCY,
            )
            # 深验部分失败时，仅对失败关键词打“人工复核”信号，避免结论偏乐观。
            scored_for_decision = _inject_manual_review_signal(
                top_scored_rows,
                failed_indexes=deep_failed_indexes,
                reason_prefix="深验阶段部分抓取失败",
            )
        except Exception as exc:
            # 深验分析异常时不中断流程，降级为快筛决策并全量提示人工复核。
            print(f"[WARN] 深验分析异常，降级为快筛决策: err={exc}")
            deep_report = {}
            scored_for_decision = _inject_manual_review_signal(
                top_scored_rows,
                reason_prefix="深验阶段分析异常",
            )

    decision_report = brain.build_exploration_decision_report(
        seed=seed,
        quick_scores=scored_for_decision,
        deep_report=deep_report,
        ranking_mode="xhs_comprehensive_default",
        candidate_count=len(candidates),
        quick_screen_top_n=len(top_scored_rows),
    )
    report_path = brain.save_global_report(decision_report, stem="explore")
    print(f">>>探索模式分析完成，报告输出: {report_path}")
    return report_path


def run_by_mode(mode: str, keyword: str) -> str:
    '''
    根据模式分发执行入口
    Args:
        mode: 运行模式（single | explore）
        keyword: 输入关键词
    Returns:
        str: 分析报告路径
    '''
    if mode == "explore":
        return run_explore_pipeline(keyword)
    if mode == "single":
        return run_pipeline(keyword)
    raise ValueError(f"不支持的模式: {mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="小红书爬虫")
    parser.add_argument("key_word", type=str, nargs="?", default=KEYWORD, help="你想探索的方向（关键词）")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["single", "explore"],
        default="single",
        help="运行模式：single（单次流程）或 explore（探索流程）",
    )
    args = parser.parse_args()
    run_by_mode(args.mode, args.key_word)