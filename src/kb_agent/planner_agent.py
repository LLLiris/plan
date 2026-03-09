from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any
from typing import Iterator

from .llm_client import ChatMessage, LLMClient
from .output_validator import OutputValidator
from .planner_context import PlannerContextBuilder
from .prompt_builder import PromptBuilder
from .slot_manager import SlotManager


@dataclass
class PlannerPlanResult:
    ok: bool
    activity_type: str
    depth_level: str
    missing_slots: dict[str, list[dict[str, str]]]
    follow_up_questions: list[str]
    plan: str
    validation: dict[str, Any]
    context: dict[str, Any]
    extracted_dimensions: dict[str, str] | None = None
    model_error: str | None = None


class ActivityPlannerAgent:
    def __init__(
        self,
        *,
        llm_client: LLMClient,
        slot_manager: SlotManager,
        context_builder: PlannerContextBuilder,
        prompt_builder: PromptBuilder,
        output_validator: OutputValidator,
    ) -> None:
        self.llm_client = llm_client
        self.slot_manager = slot_manager
        self.context_builder = context_builder
        self.prompt_builder = prompt_builder
        self.output_validator = output_validator

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        raw = (text or "").strip()
        if not raw:
            return {}
        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}

    def _heuristic_activity_type(self, user_goal: str) -> str:
        text = user_goal.lower()
        mapping = {
            "draw_lottery": ["盲盒", "抽卡", "抽奖", "lottery", "draw"],
            "theme_publish": ["上新", "主题", "ip", "发行"],
            "newcomer_growth": ["拉新", "新人", "邀请", "投稿", "裂变"],
            "synthesis": ["合成", "旧换新", "炼金", "消耗"],
            "evolution": ["进化", "升级", "升阶", "形态变化"],
        }
        for type_id, keys in mapping.items():
            if any(k in text for k in keys):
                return type_id
        return "synthesis"

    def _heuristic_depth(self, user_goal: str) -> str:
        text = user_goal.lower()

        # Explicit detail request should always escalate to detailed mode.
        if any(k in text for k in ["详细", "落地", "完整", "可执行", "直接可用", "直接执行"]):
            return "detailed"

        # Choosing a previously offered direction means user wants to move forward,
        # not stay in brainstorming mode.
        if re.search(r"(?:方向\s*[一二三四五六七八九十123456789]|选\s*方向|选择\s*方向|我想要\s*方向|就\s*这个方向)", text):
            return "outline"

        # Only stay in direction mode when user *explicitly* asks for ideas/brainstorming.
        if any(k in text for k in ["想法", "点子", "先看看", "先给思路", "给个方向", "方向建议"]):
            return "direction"

        # Default: generate a complete outline plan. The Agent should proactively
        # fill in missing parameters from evidence/knowledge rather than asking.
        return "outline"

    @staticmethod
    def _is_concrete_request(user_goal: str, user_profile: dict[str, Any]) -> bool:
        text = (user_goal or "").lower()

        if any(k in text for k in ["详细", "落地", "完整", "可执行", "直接执行", "直接可用"]):
            return True

        score = 0
        if re.search(r"\d{1,2}月\d{1,2}日|\d{4}-\d{1,2}-\d{1,2}|\d+天", text):
            score += 1
        if re.search(r"\d+\s*(元|万|w|张|份|套|人|%)", text):
            score += 1

        for key in ["人群", "目标", "玩法", "规则", "预算", "发行量", "定价", "渠道", "排期", "kpi"]:
            if key in text:
                score += 1

        score += min(len(user_profile.keys()), 3)
        return score >= 3

    def _detect_filled_slots(self, user_goal: str, user_profile: dict[str, Any],
                              extracted_dimensions: dict[str, str] | None = None) -> set[str]:
        filled: set[str] = set()
        combined = user_goal + "\n" + json.dumps(user_profile, ensure_ascii=False)
        lower = combined.lower()

        # Check all activity-type-specific slots by literal name match
        for at in self.slot_manager.activity_types:
            for slot in at.get("slots", {}).get("required", []):
                name = str(slot.get("name", ""))
                if name and name in combined:
                    filled.add(name)
            for slot in at.get("slots", {}).get("optional", []):
                name = str(slot.get("name", ""))
                if name and name in combined:
                    filled.add(name)

        # Check common slots by literal name match
        for slot in self.slot_manager.common_required_slots():
            name = str(slot.get("name", ""))
            if name and name in combined:
                filled.add(name)
        for slot in self.slot_manager.common_optional_slots():
            name = str(slot.get("name", ""))
            if name and name in combined:
                filled.add(name)

        for k in user_profile.keys():
            if isinstance(k, str):
                filled.add(k)

        # ---- Common slot heuristics ----

        # 活动大类: 发新 vs 运营
        if re.search(r"发新|发行|上新|新品|首发", combined):
            filled.add("活动大类")
        elif re.search(r"运营|促活|留存|拉新|赋能", combined):
            filled.add("活动大类")

        # 品牌馆: detect store/brand names
        if re.search(r"品牌馆|店铺|馆|store", lower):
            filled.add("品牌馆")

        # 活动目的
        purpose_keywords = {
            "用户增长": ["用户增长", "拉新", "获客", "新用户"],
            "促活与留存": ["促活", "留存", "活跃", "日活", "回流"],
            "赋能和价值回馈": ["赋能", "价值回馈", "回馈", "增值"],
            "交易增长": ["交易增长", "交易", "成交", "gmv", "销售"],
            "品牌建设": ["品牌建设", "品牌", "影响力", "知名度"],
        }
        for purpose, keywords in purpose_keywords.items():
            if any(k in lower for k in keywords):
                filled.add("活动目的")
                break

        # 指定藏品
        if re.search(r"指定.*藏品|用.*藏品|用.*卡|指定.*产品", combined):
            filled.add("指定藏品")

        # Fill from extracted dimensions (multi-dimension LLM extraction)
        if extracted_dimensions:
            dim_slot_map = {
                "activity_category": "活动大类",
                "brand_store": "品牌馆",
                "activity_purpose": "活动目的",
                "specified_product": "指定藏品",
            }
            for dim_key, slot_name in dim_slot_map.items():
                val = extracted_dimensions.get(dim_key, "")
                if val and val not in ("unknown", "none", ""):
                    filled.add(slot_name)

        # ---- Activity-type-specific slot heuristics ----

        # Heuristic slot extraction by semantics, not only literal slot names.
        if re.search(r"\d{1,2}月\d{1,2}日|\d{4}-\d{1,2}-\d{1,2}|活动周期|时间|排期|首发", combined):
            filled.update({"活动周期", "发行日期"})

        if re.search(r"妇女节|女神节|主题|ip|联名|系列", lower):
            filled.add("主题名称")

        if re.search(r"新品|sku|发行量|定价|售价|限量|清单", lower):
            filled.add("新品列表")

        if re.search(r"预算|成本|投放金额", combined):
            filled.add("总预算限制")

        if re.search(r"目标人群|用户|新人|女性|学生|白领|客群", combined):
            filled.add("目标人群")

        if re.search(r"奖励|激励|空投|优惠券|白名单|积分", combined):
            filled.add("激励机制")

        if re.search(r"合成|炼金|材料|消耗", combined):
            filled.add("消耗材料")

        if re.search(r"合成.*(产物|获得|得到)|产出", combined):
            filled.add("合成产物")

        if re.search(r"奖池|奖品|盲盒", combined):
            filled.add("奖池设置")

        if re.search(r"门槛|参与条件|资格", combined):
            filled.add("参与门槛")

        # Evolution-specific slots
        if re.search(r"进化.*规则|升级.*条件|进化.*条件|升阶.*要求", combined):
            filled.add("进化规则")

        if re.search(r"进化.*(产物|获得|得到|形态)|升级.*后", combined):
            filled.add("进化产物")

        if re.search(r"进化.*阶段|一阶|二阶|三阶|多阶", combined):
            filled.add("进化阶段")

        return filled

    def _build_follow_up_questions(self, missing_required: list[dict[str, str]], depth_level: str) -> list[str]:
        # Only generate follow-up questions in detailed mode.
        # For outline mode the Agent should auto-fill everything from evidence.
        if depth_level != "detailed":
            return []

        common_slot_names = {s["name"] for s in self.slot_manager.common_required_slots()}
        missing_common = [s for s in missing_required if s.get("name") in common_slot_names]

        qs: list[str] = []
        for s in missing_common[:3]:
            name = s.get("name", "")
            desc = s.get("desc", "")
            enum_vals = s.get("enum")
            if enum_vals:
                qs.append(f"请确认【{name}】：{desc}（可选: {', '.join(enum_vals)}）")
            else:
                qs.append(f"请补充【{name}】：{desc}")

        non_common_missing = [s for s in missing_required if s.get("name") not in common_slot_names]
        for s in non_common_missing[:3 - len(qs)]:
            qs.append(f"请补充【{s.get('name', '')}】：{s.get('desc', '')}")

        return qs

    def _extract_dimensions(self, user_goal: str) -> dict[str, str]:
        """Extract all 5 key dimensions from user goal in one LLM call."""
        bundle = self.prompt_builder.build_multi_dimension_extract_prompt(user_goal)
        resp = self.llm_client.chat(
            [
                ChatMessage(role="system", content=bundle.system),
                ChatMessage(role="user", content=bundle.user),
            ],
            temperature=0.0,
            max_tokens=500,
        )
        if not resp.ok:
            return {}
        data = self._extract_json(resp.content)
        # Validate keys
        valid_keys = {"activity_category", "brand_store", "specified_product",
                      "activity_purpose", "activity_type", "reason"}
        return {k: str(v) for k, v in data.items() if k in valid_keys}

    @staticmethod
    def _needs_category_clarification(
        user_goal: str,
        extracted_dimensions: dict[str, str],
        user_profile: dict[str, Any],
    ) -> bool:
        """Return True when user intent is generic and category should be confirmed first."""
        if (user_profile.get("活动大类") or "").strip():
            return False

        text = (user_goal or "").lower()
        category = (extracted_dimensions.get("activity_category") or "unknown").strip()

        # Explicit signals should bypass clarification.
        publish_keywords = ["发行", "上新", "新品", "首发", "发售", "上架"]
        operate_keywords = ["运营", "促活", "留存", "拉新", "合成", "抽奖", "盲盒", "进化", "升级"]
        has_publish_signal = any(k in text for k in publish_keywords)
        has_operate_signal = any(k in text for k in operate_keywords)

        # If both signals appear, ask user to choose instead of guessing.
        if has_publish_signal and has_operate_signal:
            return True

        # If no explicit signal is present and the ask is generic, ask for category first.
        generic_patterns = [
            r"新活动",
            r"做个活动",
            r"做一个活动",
            r"搞个活动",
            r"活动怎么做",
            r"节日活动",
            r"活动策划",
        ]
        is_generic = any(re.search(p, text) for p in generic_patterns)

        if is_generic and not has_publish_signal and not has_operate_signal:
            return True

        # Unknown category from extraction should also trigger clarify.
        return category in ("unknown", "")

    def _resolve_store_no_from_name(self, store_name: str) -> str | None:
        """Try to resolve a store_no from a brand/store name via vector search."""
        try:
            result = self.context_builder.store.query(
                collection_name="stores",
                query_text=store_name,
                top_k=1,
            )
            metas = result.get("metadatas", [[]])[0]
            if metas:
                return metas[0].get("store_no")
        except Exception:
            pass
        return None

    def _classify_activity_type(self, user_goal: str) -> str:
        bundle = self.prompt_builder.build_activity_classifier_prompt(user_goal)
        resp = self.llm_client.chat(
            [
                ChatMessage(role="system", content=bundle.system),
                ChatMessage(role="user", content=bundle.user),
            ],
            temperature=0.0,
            max_tokens=300,
        )
        if not resp.ok:
            return self._heuristic_activity_type(user_goal)

        data = self._extract_json(resp.content)
        candidate = str(data.get("activity_type", "")).strip()
        if candidate in self.slot_manager.all_type_ids():
            return candidate
        return self._heuristic_activity_type(user_goal)

    def _detect_depth(self, user_goal: str) -> str:
        # Rule-first baseline for robust generic-vs-concrete behavior.
        rule_depth = self._heuristic_depth(user_goal)

        # For outline/detailed, let LLM refine if possible.
        bundle = self.prompt_builder.build_depth_detector_prompt(user_goal)
        resp = self.llm_client.chat(
            [
                ChatMessage(role="system", content=bundle.system),
                ChatMessage(role="user", content=bundle.user),
            ],
            temperature=0.0,
            max_tokens=300,
        )
        if not resp.ok:
            return rule_depth

        data = self._extract_json(resp.content)
        candidate = str(data.get("depth_level", "")).strip()
        if candidate not in self.slot_manager.all_depth_ids():
            return rule_depth

        # Keep explicit heuristic signals as hard constraints.
        if rule_depth == "detailed":
            return "detailed"
        if rule_depth == "outline":
            return "outline"
        if rule_depth == "direction" and candidate == "detailed":
            return "detailed"
        return candidate

    @staticmethod
    def _should_escalate_from_direction(user_goal: str, conversation_history: list[dict[str, str]]) -> bool:
        """Escalate to outline when user is selecting from previously offered directions."""
        text = (user_goal or "").lower()

        is_selecting_direction = bool(
            re.search(r"(?:方向\s*[一二三四五六七八九十123456789]|选\s*方向|选择\s*方向|我想要\s*方向|就\s*这个方向)", text)
        )
        if not is_selecting_direction:
            return False

        # If the previous assistant reply was a direction list, a follow-up direction choice
        # should move to concrete planning.
        for turn in reversed(conversation_history or []):
            if turn.get("role") != "agent":
                continue
            agent_text = (turn.get("text") or "").lower()
            if "可选方向" in agent_text or "方向一" in agent_text:
                return True
            break
        return False

    @staticmethod
    def _build_history_messages(conversation_history: list[dict[str, str]]) -> list[ChatMessage]:
        """Convert conversation history dicts into ChatMessage objects."""
        msgs: list[ChatMessage] = []
        for turn in conversation_history:
            role = turn.get("role", "")
            text = turn.get("text", "")
            if role == "user":
                msgs.append(ChatMessage(role="user", content=text))
            elif role == "agent":
                msgs.append(ChatMessage(role="assistant", content=text))
        return msgs

    def _build_history_summary(self, conversation_history: list[dict[str, str]]) -> str:
        """Build a concise text summary of prior conversation for context injection."""
        if not conversation_history:
            return ""
        lines: list[str] = []
        for turn in conversation_history:
            role = turn.get("role", "")
            text = (turn.get("text", "") or "").strip()
            if not text:
                continue
            if role == "user":
                lines.append(f"用户: {text[:300]}")
            elif role == "agent":
                # Truncate agent replies to keep prompt manageable
                lines.append(f"Agent: {text[:800]}")
        if not lines:
            return ""
        return "以下是本次会话的历史对话（请基于此上下文理解当前需求）:\n" + "\n".join(lines) + "\n---\n"

    def plan(
        self,
        *,
        user_goal: str,
        platform: str,
        store_no: str | None = None,
        collections: list[str] | None = None,
        top_k: int = 5,
        user_profile: dict[str, Any] | None = None,
        force_activity_type: str | None = None,
        force_depth_level: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> PlannerPlanResult:
        user_profile = user_profile or {}
        conversation_history = conversation_history or []

        # Build history summary for context-aware extraction and planning
        history_summary = self._build_history_summary(conversation_history)

        # Multi-dimension extraction: extract all 5 dimensions in one call
        # Include history context so extraction understands follow-up requests
        effective_goal = history_summary + user_goal if history_summary else user_goal
        extracted_dimensions = self._extract_dimensions(effective_goal)

        # If brand store was extracted but no store_no provided, try to resolve it
        effective_store_no = store_no
        brand_store_name = extracted_dimensions.get("brand_store", "")
        if brand_store_name and brand_store_name not in ("unknown", "") and not store_no:
            resolved = self._resolve_store_no_from_name(brand_store_name)
            if resolved:
                effective_store_no = resolved

        context = self.context_builder.build(
            user_goal=user_goal,
            platform=platform,
            store_no=effective_store_no,
            collections=collections,
        )

        # Activity type: use extracted dimension, then force, then classify
        dim_activity_type = extracted_dimensions.get("activity_type", "")
        if force_activity_type:
            activity_type = force_activity_type
        elif dim_activity_type and dim_activity_type in self.slot_manager.all_type_ids():
            activity_type = dim_activity_type
        else:
            activity_type = self._classify_activity_type(user_goal)
        if activity_type not in self.slot_manager.all_type_ids():
            activity_type = self._heuristic_activity_type(user_goal)

        depth_level = force_depth_level or self._detect_depth(user_goal)
        if not force_depth_level and depth_level == "direction" and self._should_escalate_from_direction(user_goal, conversation_history):
            depth_level = "outline"
        if not force_depth_level and self._is_concrete_request(user_goal, user_profile):
            depth_level = "detailed"
        if depth_level not in self.slot_manager.all_depth_ids():
            depth_level = self._heuristic_depth(user_goal)

        # In direction mode, avoid forcing a single type unless user explicitly forced one.
        lock_activity_type = not (depth_level == "direction" and not force_activity_type)

        # Purpose-based type override is useful for concrete planning, but can over-constrain
        # exploratory asks; only apply it when type is locked.
        purpose = extracted_dimensions.get("activity_purpose", "")
        if lock_activity_type and purpose and purpose not in ("unknown", ""):
            recommended = self.slot_manager.recommend_types_by_purpose(purpose)
            if recommended and activity_type not in recommended and not force_activity_type:
                activity_type = recommended[0]

        filled = self._detect_filled_slots(user_goal, user_profile, extracted_dimensions)
        missing = self.slot_manager.find_missing_slots(activity_type, filled, depth_id=depth_level)

        missing_required = missing.get("required", [])
        follow_up_questions = self._build_follow_up_questions(missing_required, depth_level)

        bundle = self.prompt_builder.build_plan_prompt(
            user_goal=user_goal,
            platform=platform,
            activity_type=activity_type,
            lock_activity_type=lock_activity_type,
            depth_level=depth_level,
            planner_context=context,
            missing_required_slots=missing.get("required", []),
            missing_optional_slots=missing.get("optional", []),
            extracted_dimensions=extracted_dimensions,
        )

        llm_resp = self.llm_client.chat(
            [
                ChatMessage(role="system", content=bundle.system),
                *self._build_history_messages(conversation_history),
                ChatMessage(role="user", content=bundle.user),
            ],
            temperature=0.3,
            max_tokens=2500,
        )
        if not llm_resp.ok:
            return PlannerPlanResult(
                ok=False,
                activity_type=activity_type,
                depth_level=depth_level,
                missing_slots=missing,
                follow_up_questions=follow_up_questions,
                plan="",
                validation={"ok": False, "issues": ["llm_call_failed"], "citations": []},
                context=context,
                extracted_dimensions=extracted_dimensions,
                model_error=llm_resp.error,
            )

        validation = self.output_validator.validate(llm_resp.content, context)

        return PlannerPlanResult(
            ok=validation.ok,
            activity_type=activity_type,
            depth_level=depth_level,
            missing_slots=missing,
            follow_up_questions=follow_up_questions,
            plan=llm_resp.content,
            validation=asdict(validation),
            context=context,
            extracted_dimensions=extracted_dimensions,
            model_error=None,
        )

    def plan_stream(
        self,
        *,
        user_goal: str,
        platform: str,
        store_no: str | None = None,
        collections: list[str] | None = None,
        top_k: int = 5,
        user_profile: dict[str, Any] | None = None,
        force_activity_type: str | None = None,
        force_depth_level: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        user_profile = user_profile or {}
        conversation_history = conversation_history or []

        # Build history summary for context-aware extraction
        history_summary = self._build_history_summary(conversation_history)

        # Multi-dimension extraction
        yield {"type": "stage", "stage": "extract", "message": "正在提取关键维度信息（大类/品牌馆/藏品/目的/类型）..."}
        effective_goal = history_summary + user_goal if history_summary else user_goal
        extracted_dimensions = self._extract_dimensions(effective_goal)

        # If category is still ambiguous, ask user to choose between 发新/运营 first.
        category = extracted_dimensions.get("activity_category", "unknown")
        profile_category = (user_profile.get("活动大类") or "").strip()
        if profile_category:
            extracted_dimensions["activity_category"] = profile_category
        elif self._needs_category_clarification(user_goal, extracted_dimensions, user_profile):
            yield {
                "type": "clarify",
                "field": "活动大类",
                "message": "请先确认活动大方向，以便生成更准确的方案：",
                "options": [
                    {"label": "发新藏品", "value": "发新", "desc": "发行全新数字藏品（主题发行、盲盒首发等）"},
                    {"label": "运营活动", "value": "运营", "desc": "基于已有藏品做促活（合成、抽奖、拉新等）"},
                ],
            }
            return

        # Resolve store_no from brand name if needed
        effective_store_no = store_no
        brand_store_name = extracted_dimensions.get("brand_store", "")
        if brand_store_name and brand_store_name not in ("unknown", "") and not store_no:
            resolved = self._resolve_store_no_from_name(brand_store_name)
            if resolved:
                effective_store_no = resolved

        yield {"type": "stage", "stage": "context", "message": "正在检索静态与动态证据..."}
        context = self.context_builder.build(
            user_goal=user_goal,
            platform=platform,
            store_no=effective_store_no,
            collections=collections,
        )

        yield {"type": "stage", "stage": "classify", "message": "正在识别活动类型与输出深度..."}

        # Activity type: use extracted dimension, then force, then classify
        dim_activity_type = extracted_dimensions.get("activity_type", "")
        if force_activity_type:
            activity_type = force_activity_type
        elif dim_activity_type and dim_activity_type in self.slot_manager.all_type_ids():
            activity_type = dim_activity_type
        else:
            activity_type = self._classify_activity_type(user_goal)
        if activity_type not in self.slot_manager.all_type_ids():
            activity_type = self._heuristic_activity_type(user_goal)

        depth_level = force_depth_level or self._detect_depth(user_goal)
        if not force_depth_level and depth_level == "direction" and self._should_escalate_from_direction(user_goal, conversation_history):
            depth_level = "outline"
        if not force_depth_level and self._is_concrete_request(user_goal, user_profile):
            depth_level = "detailed"
        if depth_level not in self.slot_manager.all_depth_ids():
            depth_level = self._heuristic_depth(user_goal)

        # In direction mode, avoid forcing a single type unless user explicitly forced one.
        lock_activity_type = not (depth_level == "direction" and not force_activity_type)

        # Purpose-based type recommendation should only apply when type is locked.
        purpose = extracted_dimensions.get("activity_purpose", "")
        if lock_activity_type and purpose and purpose not in ("unknown", ""):
            recommended = self.slot_manager.recommend_types_by_purpose(purpose)
            if recommended and activity_type not in recommended and not force_activity_type:
                activity_type = recommended[0]

        filled = self._detect_filled_slots(user_goal, user_profile, extracted_dimensions)
        missing = self.slot_manager.find_missing_slots(activity_type, filled, depth_id=depth_level)
        missing_required = missing.get("required", [])
        follow_up_questions = self._build_follow_up_questions(missing_required, depth_level)

        bundle = self.prompt_builder.build_plan_prompt(
            user_goal=user_goal,
            platform=platform,
            activity_type=activity_type,
            lock_activity_type=lock_activity_type,
            depth_level=depth_level,
            planner_context=context,
            missing_required_slots=missing.get("required", []),
            missing_optional_slots=missing.get("optional", []),
            extracted_dimensions=extracted_dimensions,
        )

        yield {"type": "stage", "stage": "generate", "message": "正在生成方案，请稍候..."}
        chunks: list[str] = []
        for item in self.llm_client.chat_stream(
            [
                ChatMessage(role="system", content=bundle.system),
                *self._build_history_messages(conversation_history),
                ChatMessage(role="user", content=bundle.user),
            ],
            temperature=0.3,
            max_tokens=2500,
        ):
            if item.get("type") == "delta":
                text = str(item.get("content", ""))
                if text:
                    chunks.append(text)
                    yield {"type": "delta", "content": text}
            elif item.get("type") == "error":
                result = PlannerPlanResult(
                    ok=False,
                    activity_type=activity_type,
                    depth_level=depth_level,
                    missing_slots=missing,
                    follow_up_questions=follow_up_questions,
                    plan="",
                    validation={"ok": False, "issues": ["llm_call_failed"], "citations": []},
                    context=context,
                    extracted_dimensions=extracted_dimensions,
                    model_error=str(item.get("error", "llm_stream_failed")),
                )
                yield {"type": "final", "result": asdict(result)}
                return

        plan_text = "".join(chunks)
        validation = self.output_validator.validate(plan_text, context)
        result = PlannerPlanResult(
            ok=validation.ok,
            activity_type=activity_type,
            depth_level=depth_level,
            missing_slots=missing,
            follow_up_questions=follow_up_questions,
            plan=plan_text,
            validation=asdict(validation),
            context=context,
            extracted_dimensions=extracted_dimensions,
            model_error=None,
        )
        yield {"type": "final", "result": asdict(result)}
