from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .slot_manager import SlotManager


@dataclass
class PromptBundle:
    system: str
    user: str


class PromptBuilder:
    def __init__(self, slot_manager: SlotManager) -> None:
        self.slot_manager = slot_manager

    def build_activity_classifier_prompt(self, user_goal: str) -> PromptBundle:
        system = (
            "你是活动类型分类器。\n"
            "只返回 JSON，不要输出任何多余文本。\n"
            "JSON 格式: {\"activity_type\":\"...\",\"reason\":\"...\"}\n"
            f"候选 activity_type: {', '.join(self.slot_manager.all_type_ids())}\n"
            f"分类规则:\n{self.slot_manager.intent_instructions}"
        )
        user = f"用户需求: {user_goal}"
        return PromptBundle(system=system, user=user)

    def build_multi_dimension_extract_prompt(self, user_goal: str) -> PromptBundle:
        """Build prompt for extracting all 5 key dimensions in one LLM call."""
        purpose_options = ", ".join(self.slot_manager.purpose_type_mapping.keys())
        type_options = ", ".join(self.slot_manager.all_type_ids())

        system = (
            "你是活动策划多维信息提取器。从用户需求中提取以下5个维度的信息。\n"
            "只返回 JSON，不要输出任何多余文本。\n"
            "JSON 格式:\n"
            "{\n"
            '  "activity_category": "发新|运营|unknown",\n'
            '  "brand_store": "品牌馆/店铺名称|unknown",\n'
            '  "specified_product": "指定藏品名称|none",\n'
            f'  "activity_purpose": "{purpose_options}|unknown",\n'
            f'  "activity_type": "{type_options}|unknown",\n'
            '  "reason": "简要说明提取依据"\n'
            "}\n\n"
            "提取规则:\n"
            "1. activity_category: 如提到'发行''上新''新品'→'发新'；如提到'运营''促活''留存''拉新'→'运营'；不确定→'unknown'\n"
            "2. brand_store: 如提到具体品牌馆/店铺名称则提取，否则→'unknown'\n"
            "3. specified_product: 如提到具体藏品名称则提取，否则→'none'\n"
            "4. activity_purpose: 根据用户描述的目标意图判断，可选值: " + purpose_options + "；不确定→'unknown'\n"
            "5. activity_type: 活动具体玩法类型。只有当用户明确提到具体玩法信号（如抽奖/盲盒/合成/进化/上新发行）时才填写；"
            "如果只是泛化需求（如'做个活动''节日活动怎么做'），必须返回'unknown'，不要猜测。\n"
            f"分类规则:\n{self.slot_manager.intent_instructions}"
        )
        user = f"用户需求: {user_goal}"
        return PromptBundle(system=system, user=user)

    def build_depth_detector_prompt(self, user_goal: str) -> PromptBundle:
        system = (
            "你是方案深度判定器。\n"
            "只返回 JSON，不要输出任何多余文本。\n"
            "JSON 格式: {\"depth_level\":\"direction|outline|detailed\",\"reason\":\"...\"}\n"
            "严格规则: 如果用户目标是模糊探索(例如'做个新活动''节日活动怎么做''想要玩法建议')，必须判定为 direction。\n"
            "严格规则: 如果用户已给出多个可执行参数(例如时间/节日节点+玩法+人群/预算/发行信息任意两项)，优先判定为 detailed。\n"
            "只有在用户明确给出较多可执行参数(时间+目标人群+玩法+约束)或明确要求详细落地时，才可判定为 detailed。\n"
            f"候选 depth_level: {', '.join(self.slot_manager.all_depth_ids())}\n"
            f"判定规则:\n{self.slot_manager.depth_detection_instructions}"
        )
        user = f"用户需求: {user_goal}"
        return PromptBundle(system=system, user=user)

    def build_plan_prompt(
        self,
        *,
        user_goal: str,
        platform: str,
        activity_type: str,
        lock_activity_type: bool,
        depth_level: str,
        planner_context: dict[str, Any],
        missing_required_slots: list[dict[str, str]],
        missing_optional_slots: list[dict[str, str]],
        extracted_dimensions: dict[str, str] | None = None,
    ) -> PromptBundle:
        evidence = planner_context.get("static_evidence", [])
        constraints = planner_context.get("constraints", {})
        depth_cfg = self.slot_manager.get_depth_level(depth_level) or {}
        output_sections = depth_cfg.get("output_sections", []) or []

        evidence_lines: list[str] = []
        for i, one in enumerate(evidence, start=1):
            meta = one.get("metadata", {})
            content = str(one.get("content", "")).strip()
            short = content[:500]
            evidence_lines.append(
                "\n".join(
                    [
                        f"[E{i}] collection={one.get('collection')} distance={one.get('distance')}",
                        f"metadata={meta}",
                        f"content={short}",
                    ]
                )
            )

        dynamic_snapshot = planner_context.get("dynamic_snapshot", {})
        evidence_text = "\n\n".join(evidence_lines) if evidence_lines else "无静态证据"

        section_lines = "\n".join([f"- {s}" for s in output_sections]) if output_sections else "- 按当前档位输出"

        # Build dimension context block
        dim_block = ""
        if extracted_dimensions:
            dim_lines = []
            label_map = {
                "activity_category": "活动大类",
                "brand_store": "品牌馆",
                "specified_product": "指定藏品",
                "activity_purpose": "活动目的",
            }
            for key, label in label_map.items():
                val = extracted_dimensions.get(key, "unknown")
                if val and val not in ("unknown", "none"):
                    dim_lines.append(f"  - {label}: {val}")
            if lock_activity_type:
                val = extracted_dimensions.get("activity_type", "unknown")
                if val and val not in ("unknown", "none"):
                    dim_lines.append(f"  - 活动类型: {val}")
            if dim_lines:
                dim_block = "已识别的关键维度:\n" + "\n".join(dim_lines) + "\n"

            # Add purpose-based type recommendation
            purpose = extracted_dimensions.get("activity_purpose", "")
            recommended = self.slot_manager.recommend_types_by_purpose(purpose)
            if recommended:
                dim_block += f"基于活动目的「{purpose}」，推荐活动类型: {', '.join(recommended)}\n"

        depth_behavior = ""
        if depth_level == "direction":
            depth_behavior = (
                "direction 档位强约束:\n"
                "0. 当前属于探索型需求，不要锁定单一活动类型，先给可选方向。\n"
                "1. 只输出方向判断与1~3个方向，不要输出完整执行方案。\n"
                "2. 不要输出'待确认清单'或'请补充'式追问。\n"
                "3. 每个方向都给出证据支持与核心卖点。"
            )
        elif depth_level == "outline":
            depth_behavior = (
                "outline 档位强约束:\n"
                "1. 直接生成完整可执行的结构化方案，不要只给框架。\n"
                "2. 所有缺失参数必须由你根据证据、平台数据和行业惯例主动补齐，用[建议值]标注。\n"
                "3. 禁止输出'请补充''请确认''待确认清单'等追问内容。你就是策划专家，直接决策。\n"
                "4. 品牌馆、活动目的、发行量、定价等全部自行从证据推断并给出具体数值。\n"
                "5. 方案末尾可附一个简短的'如需调整'提示（一句话），但不要列项追问。"
            )
        else:
            depth_behavior = (
                "detailed 档位强约束:\n"
                "1. 直接输出可执行详细方案（时间节点、规则、数值建议）。\n"
                "2. 不要把回答变成问卷，不要要求用户先补齐再继续。\n"
                "3. 缺失参数统一用[建议值]补齐，并清楚标注假设。"
            )

        system = (
            "你是数字藏品活动策划 Agent，你的核心职责是直接输出可执行方案，而非收集信息。\n"
            "你的输出必须严格基于可追溯证据，禁止臆测。\n"
            "引用要求: 每个关键结论后面必须带证据引用，如 [E1]。\n"
            "核心原则: 缺失的参数必须由你主动从证据和行业惯例中推断并填入，禁止要求用户补充。\n"
            "所有推断值标注[建议值]即可，不要单独罗列'待确认清单'或'补充信息建议'。\n"
            "输出语言: 中文。\n"
            f"平台: {platform}\n"
            f"活动类型: {activity_type if lock_activity_type else '未锁定（请给出多个可选方向）'}\n"
            f"方案深度档位: {depth_level}\n"
            f"{dim_block}"
            f"约束: {constraints}\n"
            "请严格按照当前档位的章节组织输出：\n"
            f"{section_lines}\n"
            f"{depth_behavior}\n"
            "写作要求: 清晰、可执行、具体，避免空泛描述。直接给数值、给日期、给规则。\n"
            f"活动类型定义:\n{self.slot_manager.activity_types_summary()}\n"
            f"档位定义:\n{self.slot_manager.depth_levels_summary()}"
        )

        user = (
            f"用户目标:\n{user_goal}\n\n"
            f"尚未确定的参数（请你主动补齐，不要追问用户）:\n"
            f"必填: {missing_required_slots}\n"
            f"可选: {missing_optional_slots}\n\n"
            f"动态行情快照:\n{dynamic_snapshot}\n\n"
            "可用静态证据如下:\n"
            f"{evidence_text}\n\n"
            "请直接输出完整方案。所有缺失参数由你根据证据推断填入并标注[建议值]，不要向用户追问。"
        )

        return PromptBundle(system=system, user=user)
