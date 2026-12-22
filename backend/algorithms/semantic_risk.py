"""Explainable phrase matching for customer-service transcripts."""
import re

# Higher severity first. Patterns within a group are alternatives, not separate votes.
RULES = {
    "critical": (1.0, r"人身安全|生命危险|报警|诈骗|被盗|泄[露漏]|急救|盗刷|盗号|异常登录|异地登录|资金被转走|冻结(?:我的)?(?:银行卡|账户|账号)|不是我(?:本人)?(?:花的|操作的?|转的|支付的|申请的退款)|非本人(?:操作|交易|支付)|(?<![a-z])(?:fraud|stolen|emergency|unsafe)(?![a-z])"),
    "escalation": (.70, r"投诉|举报|起诉|监管|曝光|主管|经理|人工客服|(?<![a-z])(?:complaints?|complain|lawsuit|lawyer|supervisor|manager)(?![a-z])"),
    "refund": (.35, r"退款|退钱|退费|退回款项|重复扣费|多扣钱|(?<![a-z])refund(?![a-z])"),
    "waiting": (.35, r"一直(?:在等|等待)|等了很长时间|等了半天|等了一整天|等(?:了|待了?)?(?:很久|好久|太久|这么久|[零一二两三四五六七八九十百半几多\d]{1,5}个?(?:小时|天|周|月))|迟迟没|没(?:有)?人处理|一直没(?:有)?(?:处理|回复|到账)|(?<![a-z])waiting(?![a-z])"),
    "questioning": (.40, r"到底还要等多久|凭什么|怎么还没|为什么还没|到底能不能|怎么回事|有没有人管"),
    "dissatisfaction": (.35, r"取消|不满意|太差|解决不了|崩溃|焦虑|害怕|生气|(?<![a-z])(?:cancel|unacceptable|anxious|afraid|angry)(?![a-z])"),
}
PATTERN = re.compile("|".join(f"(?P<{name}>{rule})" for name, (_, rule) in RULES.items()), re.I)
# Only suppress a direct, local denial. Never propagate a negation across a clause.
DENIAL = re.compile(
    r"(?:不是(?:想要|想|要|来|为了)?|并不想|不想|不要|不用|无需|不需要|不打算|不打算再|"
    r"并未|没有|没发生|未曾|并非|不会|不|未)(?:再|进行|申请|要求|去|过|任何|发生|遇到|遭遇|遭到|被)?\s*$"
    r"|\b(?:no|not|never|don['’]t want to)\s+(?:a\s+)?$", re.I
)


def analyze_text(transcript: str | None) -> dict:
    text = transcript or ""
    hits = {name: [] for name in RULES}
    spans = []
    for match in PATTERN.finditer(text):
        term = match.group()
        group = match.lastgroup
        prefix = text[max(0, match.start() - 24):match.start()]
        uncertain = prefix.rstrip().endswith(("是不是", "有没有", "会不会", "是否", "不确定是否"))
        if not uncertain and DENIAL.search(prefix) and not term.startswith(("不是我", "非本人")):
            continue
        if term == "取消" and text[match.end():].startswith(("投诉", "退款", "举报")):
            continue
        if prefix.endswith("取消") and group in ("refund", "escalation"):
            continue
        if term.casefold() not in hits[group]:
            hits[group].append(term.casefold())
        spans.append([match.start(), match.end()])
    return {"keyword_hits": hits, "keyword_spans": spans, "text_risk": calculate_text_risk(hits)}


def find_keyword_hits(transcript: str | None) -> dict[str, list[str]]:
    return analyze_text(transcript)["keyword_hits"]


def calculate_text_risk(hits: dict[str, list[str]]) -> float:
    # Repeated mentions within one category cannot inflate the score.
    return round(min(1.0, sum(weight for name, (weight, _) in RULES.items() if hits.get(name))), 6)
