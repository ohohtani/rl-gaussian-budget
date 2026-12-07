# -*- coding: utf-8 -*-
"""Course presentation -> docs/gaussian_budget_rl.pptx  (python make_slides.py)
Numbers: typed in by hand from runs/summary130.txt, summary_budget.txt, summary_dtu.txt, summary40.txt, rule_check130.json,
mask_analysis.json, reward_snr.json (only the PPO + block reward MSE+LPIPS row is read from runs/eval130.json).
Figures: figs/."""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "figs")
OUT = os.path.join(HERE, "docs", "gaussian_budget_rl.pptx")
INK = RGBColor(0x1B, 0x24, 0x3A); INK2 = RGBColor(0x4A, 0x55, 0x66); MUTED = RGBColor(0x7A, 0x84, 0x94)
LINE = RGBColor(0xDF, 0xE3, 0xEA); TINT = RGBColor(0xF2, 0xF4, 0xF8); WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLUE = RGBColor(0x00, 0x72, 0xB2); BLUE_T = RGBColor(0xE3, 0xEE, 0xF7); ORANGE = RGBColor(0xD5, 0x5E, 0x00)
ORANGE_T = RGBColor(0xFB, 0xEC, 0xE2); GREEN = RGBColor(0x00, 0x9E, 0x73); ICE = RGBColor(0xB9, 0xC8, 0xE6)
FONT = "Malgun Gothic"
W, H = 13.333, 7.5

prs = Presentation(); prs.slide_width = Inches(W); prs.slide_height = Inches(H)
BLANK = prs.slide_layouts[6]


def bg(s, color):
    f = s.background.fill; f.solid(); f.fore_color.rgb = color


def text(s, x, y, w, h, runs, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=None):
    """runs: str | list of paragraphs; a paragraph is str or list of (text, {opts})"""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"): setattr(tf, m, 0)
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        if spacing: para.space_after = Pt(spacing)
        for t, o in (p if isinstance(p, list) else [(p, {})]):
            r = para.add_run(); r.text = t; f = r.font
            f.name = FONT; f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold)
            f.color.rgb = o.get("color", color)
    return tb


def box(s, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line is None: sh.line.fill.background()
    else: sh.line.color.rgb = line; sh.line.width = Pt(1)
    sh.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: sh.adjustments[0] = radius
    return sh


def circle(s, x, y, d, fill, label=None, size=14, color=WHITE):
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid(); c.fill.fore_color.rgb = fill; c.line.fill.background(); c.shadow.inherit = False
    if label:
        tf = c.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = label
        r.font.name = FONT; r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = color
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return c


def title(s, t, sub=None, n=None):
    text(s, 0.6, 0.42, 11.6, 0.8, t, size=30, bold=True)
    if sub: text(s, 0.6, 1.12, 11.8, 0.5, sub, size=15, color=INK2)
    if n is not None: text(s, 12.2, 7.0, 0.6, 0.3, str(n), size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def image(s, name, x, y, w=None, h=None):
    p = os.path.join(FIG, name)
    return s.shapes.add_picture(p, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def table(s, x, y, w, rows, colw, size=13, hl=None, header_fill=INK, rowh=0.36):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows))).table
    for j, cw in enumerate(colw): t.columns[j].width = Inches(cw)
    for i, r in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, v in enumerate(r):
            c = t.cell(i, j); c.margin_left = c.margin_right = Inches(0.08); c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid(); c.fill.fore_color.rgb = header_fill if i == 0 else (BLUE_T if hl and i in hl else (WHITE if i % 2 else TINT))
            tf = c.text_frame; tf.word_wrap = True; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            rr = p.add_run(); rr.text = v; rr.font.name = FONT; rr.font.size = Pt(size)
            rr.font.bold = (i == 0) or bool(hl and i in hl); rr.font.color.rgb = WHITE if i == 0 else INK
    return t


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


def ppo_lp_row():
    """PPO + block reward with the MSE+LPIPS reward: read from runs/eval130.json once all its seeds are evaluated."""
    import json
    import numpy as np
    from registry import POL
    res = json.load(open(os.path.join(HERE, "runs", "eval130.json")))
    ks = POL.get("ppo_loclp", [])
    if len(ks) < 3 or not all(k in res[s] for s in res for k in ks):
        return None
    f = np.array([np.mean([res[s][k] for s in res], 0) for k in ks])
    return f.mean(0)


LP = ppo_lp_row()
LPS = ["%.3f" % LP[0], "%.3f" % LP[1], "%.3f" % LP[2]] if LP is not None else ["(진행 중)"] * 3

n = 0
# 1 title ---------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, INK); n += 1
for cx, cy, d, a in [(10.2, 1.0, 2.2, BLUE), (11.6, 2.6, 1.3, ORANGE), (9.6, 3.1, 0.9, ICE), (11.0, 4.3, 0.6, BLUE)]:
    circle(s, cx, cy, d, a)
text(s, 0.8, 1.7, 8.8, 0.5, "강화학습 프로젝트 · 2026", size=16, color=ICE)
text(s, 0.8, 2.25, 8.8, 2.0, ["3D 장면을 44%로 줄여도", "덜 망가지게: 병합 정책의 강화학습"], size=36, bold=True, color=WHITE)
text(s, 0.8, 4.35, 8.6, 0.9, "3만 개 블록이 보상 하나를 나눠 갖는 credit assignment 문제를 블록 보상으로 풀고, "
     "REINFORCE · PPO · GRPO 모두에서 검증한다", size=16, color=ICE)
text(s, 0.8, 6.2, 11.5, 0.4, "양시헌 (120260614)  ·  정민주 (120260620)  ·  github.com/ohohtani/rl-gaussian-budget", size=16, color=WHITE)

# 2 summary -------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "한 장 요약", "RE10K 테스트 130장면 · 가우시안 43.75% · 시드 5개 · PSNR / SSIM / LPIPS", n)
cards = [("+0.65~0.73", "블록 보상의 효과 (dB, PPO·GRPO)", "그룹 baseline: PPO +0.73 · GRPO +0.65\nREINFORCE +1.54 (단, 장면 보상\nREINFORCE는 무작위보다 낮음)", BLUE),
         ("+1.13 dB", "사람 규칙(colvar) 대비", "블록 보상 GRPO 23.155 vs 22.022\nSSIM 0.818 vs 0.787 · LPIPS 0.220 vs 0.236\n(PSNR 119/130, LPIPS 101/130 장면)", BLUE),
         ("1/150", "장면별 최적화 대비 렌더", "렌더 1회로 규칙→최적화\n차이의 64%를 메움\nLPIPS는 더 좋음 (0.220 vs 0.225)", BLUE),
         ("0%", "보상 해킹 (실제 병합률)", "정책이 '75% 병합' 제약을 우회\n학습 보상 28 dB, 실제 22.1 dB\n→ logit 표준화 + 매 step 검사", ORANGE)]
for i, (big, lab, body, c) in enumerate(cards):
    x = 0.6 + i * 3.08
    box(s, x, 1.85, 2.85, 4.4, fill=TINT)
    text(s, x + 0.25, 2.1, 2.5, 0.9, big, size=32 if len(big) > 7 else 36, bold=True, color=c)
    text(s, x + 0.25, 3.05, 2.4, 0.4, lab, size=15, bold=True)
    text(s, x + 0.25, 3.6, 2.45, 2.4, body.split("\n"), size=13, color=INK2, spacing=4)
text(s, 0.6, 6.45, 12.1, 0.7, ["학습된 정책 중 PSNR 최고는 PPO + 블록 보상(23.199), 세 지표의 trade-off를 고려한 대표는 블록 보상 GRPO, SSIM·LPIPS는 MSE+LPIPS 블록 보상: "
                               "trade-off를 보상 설계로 고른다"], size=13, color=MUTED)
notes(s, "핵심 메시지: (1) 문제의 본질은 행동 차원 방향의 credit assignment, (2) 블록 보상이 세 추정량 모두에서 PSNR을 올림, "
         "(3) 보상에 따라 PSNR과 지각 품질 사이의 위치가 달라짐(LPIPS 가중치는 0.05 하나만 시험), (4) 보상 해킹을 발견하고 고쳤다.")

# 3 background ----------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "배경: 픽셀마다 가우시안 하나", "MVSplat은 사진 2장으로 3DGS 장면을 한 번에 만든다. 256×256 두 장 → 131,072개", n)
labels = [("원래: 2×2 블록에 4개", "keep"), ("병합: 대표 1개, 크기 4배", "merge"), ("삭제: 나머지가 구멍", "prune")]
for i, (lab, kind) in enumerate(labels):
    x0 = 0.8 + i * 2.35; y0 = 2.2
    box(s, x0, y0, 2.1, 2.1, fill=TINT)
    if kind == "keep":
        for dx in (0, 1):
            for dy in (0, 1): circle(s, x0 + 0.3 + dx * 0.8, y0 + 0.3 + dy * 0.8, 0.7, BLUE)
    elif kind == "merge":
        circle(s, x0 + 0.2, y0 + 0.2, 1.7, BLUE)
    else:
        circle(s, x0 + 0.3, y0 + 0.3, 0.7, BLUE)
        for dx, dy in ((1, 0), (0, 1), (1, 1)):
            c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x0 + 0.3 + dx * 0.8), Inches(y0 + 0.3 + dy * 0.8), Inches(0.7), Inches(0.7))
            c.fill.background(); c.line.color.rgb = MUTED; c.line.dash_style = 4; c.shadow.inherit = False
    text(s, x0, y0 + 2.25, 2.1, 0.4, lab, size=13, color=INK2, align=PP_ALIGN.CENTER)
text(s, 0.8, 5.25, 6.9, 1.6, [
    [("삭제는 구멍을 낸다: ", {"bold": True}), ("25%만 남기면 7~12 dB로 붕괴", {})],
    [("병합은 버틴다: ", {"bold": True}), ("대표(좌상단) 가우시안 + 공분산 ×4. 평균 병합(moment matching)은 깊이 경계가 번져 16.6 dB, 대표 방식은 21.9 dB", {})]],
    size=14, color=INK, spacing=6)
box(s, 8.2, 2.2, 4.5, 4.4, fill=BLUE_T)
text(s, 8.5, 2.45, 4.0, 0.5, "결정 문제", size=20, bold=True, color=BLUE)
text(s, 8.5, 3.05, 3.95, 3.4, [
    "블록 32,768개(2뷰 × 128 × 128) 중 75%를 병합 (테스트는 정확히 top-k)",
    "→ 가우시안 57,344개 (43.75%)",
    "단색 벽은 병합해도 티가 안 나지만, 경계·무늬는 뭉개진다",
    [("어느 블록을 병합할 것인가?", {"bold": True, "color": INK})]], size=15, color=INK2, spacing=10)
notes(s, "MVSplat은 고정(가중치 업데이트 없음). 학습하는 것은 병합할 블록을 고르는 작은 정책 네트워크(약 0.2M 파라미터)뿐.")

# 4 headroom ------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "학습할 여지가 있는가", "학습 없이 측정한 기준선 (테스트 40장면, 가우시안 43.75%)", n)
table(s, 0.6, 1.9, 7.4, [["방법", "PSNR", "SSIM", "LPIPS ↓"],
                         ["원본 (병합 없음, 상한)", "26.170", "0.877", "0.117"],
                         ["무작위", "21.800", "0.714", "0.342"],
                         ["colvar 규칙 (색 변화 작은 블록부터)", "22.253", "0.796", "0.222"],
                         ["장면별 최적화 · context 뷰 기준 (렌더 150회)", "23.710", "0.824", "0.215"],
                         ["장면별 최적화 · target 정답 기준 (오라클)", "24.516", "0.841", "0.214"]],
      [4.1, 1.1, 1.1, 1.1], size=14, hl=[3], rowh=0.5)
box(s, 8.5, 1.9, 4.2, 3.0, fill=TINT)
text(s, 8.8, 2.1, 3.7, 0.9, "+2.3 dB", size=40, bold=True, color=BLUE)
text(s, 8.8, 3.0, 3.7, 1.8, ["규칙 → 오라클 사이의 여유", "그중 0.8 dB는 context 기준 최적화로 닿지 않았다 (맞추는 뷰가 달라 target 정보의 순수 효과로 단정할 수는 없다)"],
     size=14, color=INK2, spacing=6)
text(s, 0.6, 5.35, 12, 1.2, ["장면별 최적화는 장면마다 150번 렌더하며 마스크를 최적화한다. 느리다.",
                             "목표: 한 번의 forward로 처음 보는 장면에 바로 쓰는 정책을 학습해 규칙과 최적화 사이를 메운다."],
     size=14, color=INK2, spacing=6)

# 5 why RL --------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "왜 강화학습인가", "미분으로 풀기 어려운 세 가지 이유", n)
why = [("이산 행동", "블록마다 병합 / 유지. 렌더러는 가우시안 값에는 미분되지만 '병합할지 말지'에는 기울기가 없다. "
                   "정책 기울기는 완화 없이 이진 계획을 샘플하고 결과만으로 배운다."),
       ("블랙박스 보상", "보상은 렌더 결과의 아무 함수여도 된다: 장면 PSNR, 블록별 오차, LPIPS 혼합. "
                       "렌더러 역전파가 필요 없어 보상을 바꾸기 쉽다."),
       ("1-step bandit도 RL", "상태 전이는 없지만 행동이 32,768차원. 어려움은 시간이 아니라 행동 차원 방향의 credit assignment. "
                             "LLM의 GRPO와 같은 구조 (프롬프트 = 장면, 응답 = 병합 계획, 보상 1회).")]
for i, (h, b) in enumerate(why):
    x = 0.6 + i * 4.1
    box(s, x, 1.9, 3.85, 3.9, fill=BLUE_T if i < 2 else TINT)
    circle(s, x + 0.25, 2.1, 0.6, BLUE, str(i + 1), size=16)
    text(s, x + 0.25, 2.9, 3.4, 0.45, h, size=18, bold=True, color=INK)
    text(s, x + 0.25, 3.45, 3.4, 2.3, b, size=13, color=INK2)
text(s, 0.6, 6.15, 12, 0.8, "그래서 이 프로젝트의 질문은 '어떤 추정량이 좋은가'보다 '3만 개 결정에 보상을 어떻게 나눠 주는가'다.",
     size=15, bold=True, color=INK)

# 6 MDP -----------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "MDP 정의", "장면 1개 = 1-step contextual bandit, 행동은 32,768차원 이진 벡터", n)
items = [("상태", "블록별 24채널 지도 (뷰당 128×128)\n4픽셀 RGB 12 · 상대 log 깊이 4 · opacity 4 · log 공분산 trace 4\ncontext 사진에서만 얻음 (target 정보 없음)", BLUE),
         ("행동", "블록마다 병합 / 유지\n정책은 블록 logit을 내고, 확률 p = σ(logit + s)로 샘플", BLUE),
         ("보상", "병합 장면을 학습 target 뷰에서 렌더한 결과\n장면 보상 = PSNR 하나 · 블록 보상 = 블록 자리의 국소 오차", ORANGE),
         ("예산", "학습은 기대 예산, 테스트는 정확한 예산\n학습: shift s를 이분탐색해 E[병합]=0.75\n테스트: logit 상위 75%를 정확히 병합 (top-k)", ORANGE)]
for i, (k, v, c) in enumerate(items):
    x = 0.6 + (i % 2) * 6.15; y = 1.85 + (i // 2) * 2.45
    box(s, x, y, 5.9, 2.2, fill=TINT)
    circle(s, x + 0.25, y + 0.3, 0.75, c, k, size=14)
    text(s, x + 1.25, y + 0.3, 4.4, 1.8, v.split("\n"), size=14, color=INK2, spacing=4)
notes(s, "근사 두 가지를 숨기지 않는다: (1) shift s는 기울기에서 상수 취급(stop-gradient), (2) 학습은 Bernoulli, 테스트는 결정적 top-k. "
         "블록이 3만 개라 실제 병합 비율 차이는 약 0.24%p. "
         "κ=2 표준화로 정책의 엔트로피가 고정되어, 학습 후에도 두 샘플이 약 7,500개 블록에서 다르다(reward_snr.json). "
         "학습은 이 확률적 정책의 기대 보상을, 테스트는 greedy top-k를 평가한다.")

# 7 setup ---------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "정책 네트워크와 학습 설정", "모든 방법이 같은 네트워크·입력·예산·렌더 비용을 쓴다", n)
table(s, 0.6, 1.9, 6.2, [["항목", "값"],
                         ["네트워크", "dilated CNN, 7층, 64ch, 약 0.2M 파라미터"],
                         ["수용영역", "약 35×35 블록 (70×70 픽셀)"],
                         ["입력에 없는 것", "다른 뷰, target 시점"],
                         ["옵티마이저", "Adam, lr 3e-4, grad clip 1.0"],
                         ["배치", "장면 1개 / step, 2000 step"],
                         ["그룹 크기 G", "8 (장면당 렌더 8회)"],
                         ["logit 표준화", "장면별 z-score × κ=2"]],
      [1.9, 4.3], size=13, rowh=0.5)
table(s, 7.2, 1.9, 5.5, [["데이터 · 평가", "값"],
                         ["데이터셋", "RE10K (실내외 동영상)"],
                         ["학습 장면", "385개 (train 청크 30개)"],
                         ["학습 뷰", "context 2장, 간격 45~192 프레임, target 1장"],
                         ["평가", "공식 인덱스 130장면, target 3장 (곡선은 앞 40장면)"],
                         ["시드", "주요 방법 5개, LPIPS 혼합 보상 3개"],
                         ["MVSplat", "공개 re10k 체크포인트, 고정"],
                         ["학습 시간", "RTX 3090에서 11~13분 / run (LPIPS 혼합 17~22분)"]],
      [1.7, 3.8], size=13, rowh=0.5)
text(s, 0.6, 6.25, 12, 0.6, "테스트 장면과 target 뷰는 평가에만 쓴다. 정책 입력은 context 사진에서 얻은 정보뿐이다.", size=13, color=MUTED)

# 7b setup: data, metrics, environment -------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "실험 셋업: 데이터 · 평가 지표 · 환경", "모든 수치는 같은 평가 프로토콜에서 나왔다", n)
cols = [("데이터와 전처리", BLUE_T, [
            "RE10K: 실내외 부동산 영상, 프레임별 카메라 포즈 제공",
            "MVSplat의 .torch 청크와 로더를 그대로 사용 (리사이즈 + 중앙 크롭 → 256×256, 카메라 내부 파라미터도 함께 보정)",
            "학습: train 청크 30개의 385장면, context 2장(간격 45~192 프레임) + target 1장을 매 step 무작위 샘플",
            "평가: 공식 evaluation_index의 고정 뷰(context 2장, target 3장), 130장면 = 개발 40 + 새 90"]),
        ("평가 지표", TINT, [
            "PSNR ↑ (dB): 픽셀 제곱오차 기반 화질",
            "SSIM ↑: 밝기·대비·구조의 국소 유사도",
            "LPIPS ↓: VGG 특징 거리, 사람이 느끼는 지각 차이",
            "세 지표 모두 MVSplat 공식 구현, target 뷰 평균 → 장면 평균",
            "신뢰구간: 시드별 130장면 평균들에 t 분포 95% (자유도 n−1)",
            "쌍대 비교: 장면별 시드 평균으로 paired t-검정 + 이긴 장면 수"]),
        ("실험 환경", TINT, [
            "GPU: RTX 3090 24 GB (블록 보상 GRPO의 lr·G 실험만 별도 서버 GPU)",
            "Windows 11 · Python 3.12 · PyTorch 2.13 · CUDA 13.0",
            "MVSplat 커밋 01f9a28, rasterizer 커밋 1250c42 (setup 스크립트가 고정)",
            "MVSplat 가중치 고정, 학습하는 것은 정책 0.2M 파라미터뿐",
            "평가는 결정적 (저장된 정책 재평가 = 비트 단위 일치)"])]
for i, (h, fill, lines) in enumerate(cols):
    x = 0.6 + i * 4.1
    box(s, x, 1.85, 3.85, 5.0, fill=fill)
    text(s, x + 0.25, 2.05, 3.4, 0.45, h, size=17, bold=True, color=BLUE)
    text(s, x + 0.25, 2.6, 3.4, 4.2, lines, size=12, color=INK2, spacing=6)

# 8 GRPO ----------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "GRPO: 같은 장면 안에서 비교해 배운다", "Group Relative Policy Optimization — 여러 번 시도하고, 그룹 평균보다 잘한 쪽을 강화", n)
steps = [("1", "장면 하나", "학습 장면 + 다른 시점의 정답 사진"), ("2", "계획 8개 샘플", "블록 확률대로 동전을 던져 병합 계획 8개"),
         ("3", "각각 채점", "정답 시점에서 렌더 (렌더러 미분 불필요)"), ("4", "그룹 안에서 비교", "A = (r − 그룹평균) / 그룹표준편차"),
         ("5", "확률 수정", "A>0인 계획의 선택은 더 자주, A<0은 덜")]
for i, (k, h, b) in enumerate(steps):
    x = 0.6 + i * 2.48
    box(s, x, 1.9, 2.28, 2.5, fill=TINT)
    circle(s, x + 0.2, 2.1, 0.6, BLUE, k, size=16)
    text(s, x + 0.2, 2.85, 1.95, 0.4, h, size=15, bold=True)
    text(s, x + 0.2, 3.3, 1.95, 1.0, b, size=13, color=INK2)
box(s, 0.6, 4.75, 12.1, 2.1, fill=BLUE_T)
text(s, 0.9, 4.95, 11.5, 0.4, "비교한 세 추정량 (모두 장면당 8번 렌더 = 같은 렌더 예산, PPO는 업데이트 4배)", size=16, bold=True, color=BLUE)
text(s, 0.9, 5.45, 11.5, 1.4, [
    [("REINFORCE: ", {"bold": True}), ("모든 장면에 걸친 보상 이동평균(EMA 0.95)을 baseline으로", {})],
    [("PPO: ", {"bold": True}), ("그룹 표준화 어드밴티지 + 같은 표본으로 4 epoch, 블록별 확률비 clip 0.2", {})],
    [("GRPO: ", {"bold": True}), ("그룹 표준화 어드밴티지, 1회 업데이트", {})]], size=13, color=INK2, spacing=4)
notes(s, "REINFORCE·GRPO의 손실 = −mean A · log π(a), log π는 블록별 Bernoulli log-prob. PPO는 블록마다 확률비를 따로 clip하는 factor-wise surrogate. 세 추정량 각각에 장면 보상과 블록 보상을 붙여 3×2 비교를 한다.")

# 9 credit assignment measured ------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "문제: 보상 하나를 1만 개 결정이 나눠 갖는다", "같은 장면에서 뽑은 8개 계획을 렌더해 측정 (학습 장면 10개, reward_snr.py)", n)
table(s, 0.6, 1.9, 12.1, [["측정 (학습 전 정책)", "값", "뜻"],
                          ["두 계획에서 서로 다른 블록 수", "10,116 / 32,768", "한 번의 보상 차이에 1만 개의 결정이 섞여 있다"],
                          ["같은 장면 8개 계획의 PSNR 표준편차", "0.030 dB", "그 1만 개를 구별할 신호가 이것뿐"],
                          ["장면 간 PSNR 표준편차", "1.51 dB (약 50배)", "장면 난이도가 신호를 덮는다 → 장면 간 baseline에 불리"]],
      [4.2, 2.6, 5.3], size=14, rowh=0.62)
box(s, 0.6, 4.75, 5.9, 2.1, fill=ORANGE_T)
text(s, 0.85, 4.95, 5.5, 1.8, [[("장면 보상의 한계", {"bold": True, "color": ORANGE})],
                              "블록 하나의 선택이 PSNR에 주는 영향은 나머지 1만 개 선택의 무작위성에 묻힌다. 장면 간 baseline을 쓰면 장면 난이도(50배)까지 섞인다."],
     size=13, color=INK2, spacing=4)
box(s, 6.8, 4.75, 5.9, 2.1, fill=BLUE_T)
text(s, 7.05, 4.95, 5.5, 1.8, [[("해결 방향", {"bold": True, "color": BLUE})],
                              "보상을 블록 단위로 쪼갠다. 블록마다 '자기 가우시안이 그려지는 자리의 오차'를 주면, 이웃이 아닌 먼 블록들의 무작위성은 빠진다."],
     size=13, color=INK2, spacing=4)
notes(s, "장면 간 baseline(REINFORCE의 EMA, 계수 0.95)은 따로 튜닝하지 않았다. 비교한 설정 안에서 그룹 baseline보다 효과가 낮았다는 것까지만 말할 수 있다.")

# 10 block reward -------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "제안: 블록 보상 (local credit)", "블록마다 자기 자리의 오차를 보상으로 주고, 블록마다 그룹 안에서 비교한다", n)
flow = [("투영", "블록 대표 가우시안 중심을\ntarget 카메라로 투영\n(앞쪽 + 화면 안 = 보임)"),
        ("오차 지도", "렌더 vs 정답의 픽셀별\n제곱오차를 9×9 box blur\n(선택: + 0.05 × LPIPS 지도)"),
        ("블록 보상", "투영 위치의 blur 오차를\nbilinear 샘플, R = −오차"),
        ("블록별 그룹 비교", "D = R − 그룹평균(블록마다)\nA = D / std(D)\n안 보이는 블록 A = 0")]
for i, (h, b) in enumerate(flow):
    x = 0.6 + i * 3.1
    box(s, x, 1.95, 2.8, 2.35, fill=BLUE_T)
    text(s, x + 0.2, 2.1, 2.4, 0.4, h, size=16, bold=True, color=BLUE)
    text(s, x + 0.2, 2.6, 2.45, 1.6, b.split("\n"), size=13, color=INK2)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.83), Inches(2.95), Inches(0.24), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = MUTED; a.line.fill.background()
text(s, 0.6, 4.6, 6.0, 0.4, "성질 · 검증", size=16, bold=True)
text(s, 0.6, 5.05, 6.0, 1.9, ["보상만 바꾼다: 렌더러 미분 없음 (여전히 RL), 어느 추정량에도 붙는다",
                             "8개 샘플이 모두 같은 행동인 블록은 ΣA=0이라 기울기 자동 0",
                             "투영 위치 테스트: 32,768개 블록 모두 자기 픽셀 안 (≤0.5 px, 중앙값 0.175 px)"], size=13, color=INK2, spacing=6)
text(s, 6.9, 4.6, 5.8, 0.4, "한계 (정직하게)", size=16, bold=True, color=ORANGE)
text(s, 6.9, 5.05, 5.8, 1.9, ["대리 신호: 맞으려면 블록 효과가 창 안에 머물러야 함 → 측정 결과 부호 98.9% 일치 (다음 장)",
                             "가림(occlusion) 미처리, 9×9 창이 겹침",
                             "창 크기 9 하나만 사용, 튜닝하지 않음"], size=13, color=INK2, spacing=6)

# 10b block-reward bias, measured ---------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "블록 보상은 얼마나 정확한가: 국소 오차 변화를 직접 측정", "학습된 정책이 뽑은 계획에서 블록 하나만 뒤집어 다시 렌더 (학습 장면 10개 × 300블록, block_bias.py)", n)
image(s, "fig11_block_bias.png", 0.4, 1.6, w=8.6)
table(s, 9.2, 1.7, 3.7, [["측정", "값"],
                         ["부호 일치", "98.9%"],
                         ["장면별 부호 일치", "96.6–100%"],
                         ["상관 / 기울기", "0.91 / 1.01"],
                         ["국소성 중앙값", "1.00"],
                         ["국소성 평균", "0.974"]], [2.2, 1.5], size=13, rowh=0.42)
box(s, 9.2, 4.45, 3.7, 2.4, fill=BLUE_T)
text(s, 9.4, 4.6, 3.35, 2.2, [[("읽는 법", {"bold": True, "color": BLUE})],
                              "블록 보상의 방향은 장면 전체 오차 변화와 거의 항상 같다. 블록 하나의 효과(중앙값 0.00016 dB)는 장면 보상 잡음(0.030 dB)의 약 1/190 → 장면 보상으로는 안 보이던 신호"],
     size=12, color=INK2, spacing=3)
box(s, 0.6, 5.75, 8.3, 1.1, fill=ORANGE_T)
text(s, 0.85, 5.85, 7.9, 0.95, [[("예외: ", {"bold": True, "color": ORANGE})],
                               "예외 장면 하나(3e9346…)는 국소성 0.57·상관 0.26 (부호는 97.6% 유지). 원인은 큰 가우시안: 타깃 뷰에서 창 절반(4.5 px)보다 큰 블록 17개가 오차 변화의 44%를 차지하고 그 국소성은 0.10 (나머지 0.94). 크기와 국소성의 순위상관은 10장면 모두 음수(전체 −0.72)"],
     size=12, color=INK2)
notes(s, "블록 보상이 '대리 신호'라는 한계를 말로만 두지 않고 직접 쟀다. 점선 y=x 위에 거의 모든 점이 놓인다. 표본 계획 주변의 유한차분 측정이라 정책 기울기의 불편성 증명은 아니다. 실패 사례도 함께 보고.")

# 11 hack ---------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "보상 해킹: 정책이 예산 제약을 우회했다", "덜 병합할수록 PSNR이 오르므로, 정책은 '75% 병합'을 지키지 않는 길을 찾았다", n)
image(s, "fig2_hack.png", 1.45, 1.65, w=10.4)
box(s, 0.6, 5.55, 5.9, 1.5, fill=ORANGE_T)
text(s, 0.85, 5.7, 5.5, 1.3, [[("무슨 일이: ", {"bold": True, "color": ORANGE})],
                             "logit을 −10³ 규모(중앙값 −1,441~−2,459, 일회성 측정)까지 밀어 shift가 +30에 포화 → 실제로는 거의 병합하지 않음. 학습 보상 28 dB, 실제 평가 22.1 dB (규칙보다 낮음)"],
     size=13, color=INK2)
box(s, 6.8, 5.55, 5.9, 1.5, fill=BLUE_T)
text(s, 7.05, 5.7, 5.5, 1.3, [[("수정: ", {"bold": True, "color": BLUE})],
                             "장면별 logit 표준화 × κ=2로 스케일 자유도 제거 + 매 step 실제 병합 비율 assert (|E−0.75|<0.01). 해킹 기간 결과는 전부 무효 처리"],
     size=13, color=INK2)
notes(s, "소프트 제약 → 로짓 포화로 우회 → 장면별 정규화 + 매 스텝 검사로 하드 제약. 이 발표의 모든 수치는 수정 후 결과. 무효 run은 runs/invalid_budgetleak/에 보관.")

# 12 main result: 2x2 ---------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "주 결과: 블록 보상은 세 추정량 모두를 올린다", "추정량 × 보상 단위 · 테스트 130장면 · 시드 5개 · 화살표 = 보상만 바꾼 변화", n)
image(s, "fig8_2x2.png", 1.2, 1.55, w=10.9)
table(s, 0.6, 5.75, 12.1, [["PSNR (±: 시드 5개 95% 신뢰구간)", "REINFORCE", "PPO", "GRPO"],
                          ["장면 보상 → 블록 보상", "21.444 ±0.494 → 22.982 ±0.075", "22.473 ±0.227 → 23.199 ±0.016", "22.505 ±0.039 → 23.155 ±0.044"],
                          ["변화 (블록 쪽이 나은 장면 수)", "+1.54 (128/130)", "+0.73 (123/130)", "+0.65 (125/130)"]],
      [3.4, 2.9, 2.9, 2.9], size=11, rowh=0.36)
notes(s, "장면 단위 쌍대 검정 p<1e-29, 시드 단위 Welch p≤9e-4(5 vs 5). REINFORCE·PPO는 시드 편차도 줄어든다 (±0.49 → ±0.08, ±0.23 → ±0.02; GRPO는 비슷). 장면 보상 REINFORCE는 무작위 규칙(21.581)보다도 낮은 약한 기준선이라, 블록 보상 효과의 보수적인 크기는 PPO·GRPO의 +0.65~+0.73이다. 장면 보상에서 1 dB 넘게 벌어지던 추정량 차이가 블록 보상에서는 0.22 dB 안으로 모인다. "
         "대가: LPIPS가 GRPO +0.004, REINFORCE +0.008, PPO +0.012 나빠진다 (다음 장). "
         "대조군: 장면 보상을 PSNR 대신 블록 보상과 같은 −MSE로 바꾼 GRPO(시드 5개)는 22.460 / SSIM 0.820 / LPIPS 0.214로 장면 PSNR 보상과 거의 같다. "
         "블록 보상 GRPO가 이 대조군보다 PSNR +0.70(126/130), SSIM 구별 안 됨, LPIPS 0.006 나쁨. "
         "그룹 표준화 아래에서 PSNR과 −MSE는 1차 근사로 같은 어드밴티지를 주므로(그룹 안 MSE 변동 약 0.7%) 대조군의 null은 예상된 결과다. "
         "이 대조군은 로그 변환이 원인이 아님을 확인할 뿐이고, 블록 보상의 어느 요소가 기여했는지는 분리하지 않았다.")

# 13 trade-off ----------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "PSNR과 지각 품질: 보상으로 고른다", "같은 블록 보상이라도 추정량과 보상 내용에 따라 위치가 다르다 (130장면)", n)
image(s, "fig10_tradeoff.png", 0.5, 1.55, h=5.15)
table(s, 8.35, 1.7, 4.45, [["방법", "PSNR", "SSIM", "LPIPS↓"],
                           ["PPO + 블록", "23.199", "0.809", "0.232"],
                           ["블록 보상 GRPO", "23.155", "0.818", "0.220"],
                           ["GRPO, MSE+LPIPS", "22.966", "0.826", "0.208"],
                           ["PPO, MSE+LPIPS", *LPS]],
      [1.75, 0.9, 0.9, 0.9], size=11, hl=[2], rowh=0.42)
text(s, 8.35, 4.0, 4.45, 3.0, [
    [("PSNR 최고 (학습된 정책 중): ", {"bold": True}), ("PPO + 블록. 대신 SSIM·LPIPS를 잃는다 (각각 119·122/130 장면에서 GRPO보다 나쁨). 배치당 반복 4회 이상에서 나타남 → 21쪽", {})],
    [("대표 (trade-off 고려): ", {"bold": True}), ("블록 보상 GRPO. PSNR 차이 0.044 dB, LPIPS는 0.013 낮다", {})],
    [("지각 품질: ", {"bold": True}), ("MSE + 0.05·LPIPS 블록 보상. GRPO·PPO 모두 SSIM 0.825 이상(렌더 150회 최적화보다 높음), LPIPS 0.21 이하", {})]],
    size=12, color=INK2, spacing=6)
notes(s, "PPO + 블록의 LPIPS 손해(+0.013)는 블록 보상 GRPO가 colvar 대비 얻은 LPIPS 이득(0.016)의 약 80%를 되돌린다. PSNR 이득 0.044 dB는 colvar 대비 이득 1.13 dB의 4%. "
         "학습 곡선상 PPO + 블록의 LPIPS 악화는 1000 step 이후에 생긴다 (같은 표본 4 epoch가 MSE를 더 강하게 최적화). LPIPS 가중치 0.05는 MVSplat 학습 손실의 값, 튜닝 없음.")

# 14 all baselines ------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "전체 비교: 규칙 · 학습 · 장면별 최적화", "큰 점 = 시드 평균, 작은 점 = 시드 · 점선 = 원본(병합 없음)", n)
image(s, "fig6_final.png", 0.5, 1.55, h=4.75)
text(s, 10.0, 1.7, 2.8, 0.4, "블록 보상 GRPO 대비", size=14, bold=True)
text(s, 10.0, 2.15, 2.8, 4.5, [
    [("colvar 규칙", {"bold": True})], "PSNR −1.13 (RL 우세 119/130), SSIM −0.031, LPIPS +0.016",
    [("장면 보상 GRPO", {"bold": True})], "PSNR −0.65 (125/130), SSIM 같음, LPIPS −0.004",
    [("장면별 최적화 (렌더 150회)", {"bold": True})], "PSNR +0.64, LPIPS +0.006 (RL이 더 좋음)"], size=12, color=INK2, spacing=3)
text(s, 0.6, 6.5, 12.1, 0.5, "렌더 1회로 규칙→장면별 최적화 차이의 64%를 메운다. 손규칙 '거리 규칙'은 LPIPS만 가장 낮다(0.204) → 22쪽",
     size=13, color=MUTED)

# 15 generalisation -----------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "일반화: 새 장면, 새 예산", "m=0.75로 학습한 정책을 다시 학습하지 않고 m=0.5 · 0.9에서 평가 (colvar 대비 차이, 130장면)", n)
image(s, "fig9_budget.png", 1.4, 1.55, w=10.5)
box(s, 0.6, 6.0, 5.9, 1.1, fill=TINT)
text(s, 0.85, 6.1, 5.5, 0.95, [[("하이퍼파라미터 선택에 쓰지 않은 90장면: ", {"bold": True})],
                              "colvar 대비 +1.19 (82/90), 장면 보상 GRPO 대비 +0.68 (87/90): 개발 40장면보다 차이가 크다"], size=12, color=INK2)
box(s, 6.8, 6.0, 5.9, 1.1, fill=TINT)
text(s, 7.05, 6.1, 5.5, 0.95, [[("학습 안 한 예산: ", {"bold": True})],
                              "블록 보상이 장면 보상 GRPO보다 m=0.5 +0.71, m=0.9 +0.48. 단 m=0.9에선 블록 보상(MSE)·장면 PSNR 보상 GRPO·PPO의 LPIPS가 colvar보다 +0.003~+0.008 나쁨"],
     size=12, color=INK2)

# 15b DTU ---------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "일반화: 새 데이터셋 (DTU)", "RE10K에서 학습한 정책을 재학습 없이 DTU에 적용 · MVSplat 교차 데이터셋 프로토콜 · 15 scan × 4 = 60예제", n)
image(s, "fig13_dtu.png", 1.55, 1.5, w=10.2)
box(s, 0.6, 5.75, 3.85, 1.3, fill=BLUE_T)
text(s, 0.8, 5.82, 3.5, 1.2, [[("블록 > 장면, 세 추정량 모두", {"bold": True, "color": BLUE})],
                              "PSNR REINFORCE +0.55 · PPO +0.22 · GRPO +0.19 (14~15/15 scan, p<0.003)"], size=12, color=INK2)
box(s, 4.73, 5.75, 3.85, 1.3, fill=TINT)
text(s, 4.93, 5.82, 3.5, 1.2, [[("블록 보상만 규칙을 이긴다", {"bold": True})],
                               "블록 GRPO vs colvar: PSNR +0.16 · SSIM +0.019 · LPIPS −0.013 (각 14/15). 장면 GRPO는 PSNR 차이 검출 안 됨(p=0.21)"],
     size=12, color=INK2)
box(s, 8.86, 5.75, 3.85, 1.3, fill=TINT)
text(s, 9.06, 5.82, 3.5, 1.2, [[("데이터 확인", {"bold": True})],
                               "공식 DTU 파일에서 변환. 병합 없는 MVSplat 13.99/0.478/0.384 = 논문 13.94/0.473/0.385 재현"],
     size=12, color=INK2)
notes(s, "물체 중심·단색 배경·넓은 시점 간격으로 RE10K와 분포가 다르다. 규칙→장면별 최적화 차이의 54~63%를 렌더 없이 메운다(RE10K 64%). "
         "RE10K와 달리 블록 보상의 LPIPS 손해가 없다(오히려 −0.005, 약한 신호). scan1은 이 PC에 없어 제외.")

# 16 curves -------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "학습 곡선", "학습 중 평가(앞 40장면) · 선 = 시드 5개 평균, 띠 = 시드 최소~최대, 점선 = 블록 보상 변형", n)
image(s, "fig1_curves.png", 0.75, 1.55, w=11.8)
text(s, 0.6, 6.15, 12.1, 1.0, ["블록 보상(점선·진한 선)이 세 추정량 모두에서 학습 내내 위에 있다. 장면 보상 REINFORCE는 시드마다 크게 흔들린다.",
                               "PPO + 블록의 LPIPS는 1000 step 이후 나빠진다. 모든 수치는 최종 step 정책이며 중간 최고점을 고르지 않았다."],
     size=13, color=INK2, spacing=4)

# 17 hparam -------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "하이퍼파라미터 민감도", "블록 보상 GRPO · 시드 0~2 · 테스트 40장면 · 기준(lr 3e-4, G 8)은 로컬 RTX 3090, 나머지는 서버 GPU", n)
image(s, "fig5_hparam.png", 1.05, 1.7, w=11.2)
box(s, 0.6, 5.55, 5.9, 1.4, fill=TINT)
text(s, 0.85, 5.7, 5.5, 1.2, [[("G (샘플 수)", {"bold": True})], "40장면·시드 3개에서 G 4와 8의 차이는 0.004 이내 (기기 차이와 분리 안 됨). 렌더 비용을 줄일 여지가 있다"],
     size=13, color=INK2)
box(s, 6.8, 5.55, 5.9, 1.4, fill=TINT)
text(s, 7.05, 5.7, 5.5, 1.2, [[("학습률에 민감해 보임", {"bold": True})], "1e-4: PSNR −0.115 · 1e-3: PSNR 같지만 SSIM −0.005, LPIPS +0.008 (39/40 악화). lr 실험도 서버 run이라 기기 차이와 분리 안 됨"],
     size=13, color=INK2)

# 17b PPO epochs / clip -------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "PPO의 trade-off는 어디서 오나: 같은 표본의 반복 업데이트", "PPO + 블록 보상 · 배치당 반복 횟수와 clip만 변경 · 시드 0~2 · 테스트 40장면 · 기준 = 반복 4, clip 0.2", n)
image(s, "fig12_ppo_hparam.png", 1.05, 1.7, w=11.2)
box(s, 0.6, 5.55, 3.85, 1.45, fill=TINT)
text(s, 0.8, 5.65, 3.5, 1.3, [[("반복 1~2회", {"bold": True})], "SSIM +0.010 (38/40), LPIPS −0.015 (39/40). PSNR −0.03은 검출되지 않음 (p ≥ 0.15)"],
     size=12, color=INK2)
box(s, 4.73, 5.55, 3.85, 1.45, fill=TINT)
text(s, 4.93, 5.65, 3.5, 1.3, [[("반복 4 ≈ 8, clip은 비단조", {"bold": True})], "4회부터 지각 품질 손해. clip 0.1·0.3 모두 0.2보다 약간 좋아 clip 효과는 판단 보류"],
     size=12, color=INK2)
box(s, 8.86, 5.55, 3.85, 1.45, fill=BLUE_T)
text(s, 9.06, 5.65, 3.5, 1.3, [[("구현 검증", {"bold": True, "color": BLUE})], "반복 1회 PPO = 블록 보상 GRPO (확률비 1). 같은 시드끼리 0.003 dB 안에서 일치"],
     size=12, color=INK2)
notes(s, "PPO가 PSNR만 높고 LPIPS가 나쁜 이유를 분해. 반복 횟수를 1~2회로 줄이면 지각 품질 손해가 사라지고, 그 대가로 얻는 PSNR은 측정되지 않을 만큼 작다 → 대표 방법은 블록 보상 GRPO. 같은 표본의 재사용과 총 업데이트 수 중 어느 쪽이 원인인지는 분리하지 않았다.")

# 18 what learned -------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "정책이 배운 것: 먼 블록을 남긴다", "남긴(병합하지 않은) 블록 비율 · 무작위면 어디서나 25% · 테스트 40장면, 시드 0", n)
image(s, "fig7_keep.png", 0.5, 1.55, w=8.9)
table(s, 0.6, 5.4, 8.8, [["손규칙 (130장면, 학습 없음)", "PSNR", "SSIM", "LPIPS ↓"],
                         ["거리 규칙: 가까운 75% 병합", "21.866", "0.822", "0.204"],
                         ["colvar + 거리 (z-score 합)", "22.147", "0.801", "0.228"],
                         ["블록 보상 GRPO", "23.155", "0.818", "0.220"]], [4.9, 1.3, 1.3, 1.3], size=12, hl=[3], rowh=0.4)
text(s, 9.7, 1.8, 3.0, 5.2, ["장면 보상 REINFORCE를 빼면, 시드 0 정책들은 먼 블록을 남기고 가까운 블록을 합친다. colvar 규칙에는 없는 전략이다.",
                             "장면 보상 REINFORCE(시드 0)만 반대(먼 블록 0.05)로 갔고, 같은 시드의 블록 보상 REINFORCE는 0.39 (다른 시드는 확인 안 함).",
                             "관찰을 손규칙으로 옮기면 PSNR −1.0~−1.3 dB: RL은 거리 이상을 배웠다."],
     size=13, color=INK2, spacing=10)

# 19 qualitative --------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "정성 비교", "장면 선정 규칙(130장면): 블록 보상 GRPO의 colvar 대비 이득 상위 10%(+2.18) · 중앙값(+1.22) · 최저(−0.78 dB)", n)
image(s, "fig3_qual.png", 1.35, 1.6, h=5.75)

# 20 discussion ---------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "토의: 이 문제에서 RL은 무엇을 보여줬나", None, n)
pts = [("1", "credit assignment가 성능을 가른다", "보상 차이 0.03 dB를 1만 개 결정이 나눠 갖는다. 블록 보상은 투영과 국소 오차만으로 이를 완화해 세 추정량 모두 PSNR 상승(PPO·GRPO +0.65~+0.73, REINFORCE +1.54는 약한 기준선 대비; DTU +0.19~+0.55). 추정량 차이보다 보상 단위가 크다. −MSE 대조군(블록 보상보다 0.70 dB 낮음)은 로그 변환이 원인이 아님을 확인할 뿐, 어느 요소가 기여했는지는 분리하지 않았다."),
       ("2", "장면 보상에서는 그룹 baseline이 더 효과적", "장면 간 편차(1.5 dB)가 신호의 50배. 비교한 설정에서 장면 간 EMA baseline(REINFORCE)은 가장 낮고 가장 흔들렸으며, 시드 0에서는 반대 전략으로 갔다."),
       ("3", "보상에 따라 PSNR·지각 품질의 위치가 달라진다", "학습 정책 중 PSNR 최고(PPO + 블록) · 대표(블록 보상 GRPO) · 지각 품질(MSE+LPIPS 블록 보상, 가중치 0.05 하나만 시험). 렌더러 미분이 필요 없는 RL 보상이라 바꾸기 쉽다."),
       ("4", "RL 특유의 실패: 제약 우회", "소프트 제약은 학습 신호가 강하면 뚫린다. 구조적 제약(logit 표준화)과 매 step 검사가 필요했다.")]
for i, (k, h, b) in enumerate(pts):
    y = 1.4 + i * 1.38
    circle(s, 0.6, y + 0.05, 0.6, BLUE if i < 3 else ORANGE, k, size=16)
    text(s, 1.45, y, 11.2, 0.4, h, size=16, bold=True)
    text(s, 1.45, y + 0.45, 11.2, 0.85, b, size=13, color=INK2)

# 21 limitations --------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, WHITE); n += 1
title(s, "한계와 다음 단계", None, n)
box(s, 0.6, 1.5, 5.9, 4.6, fill=ORANGE_T)
text(s, 0.9, 1.7, 5.4, 0.4, "한계", size=18, bold=True, color=ORANGE)
text(s, 0.9, 2.25, 5.4, 3.8, ["정책 입력에 다른 뷰·target 시점 정보 없음 → 가림·시점 차이를 직접 추론 못 함",
                             "블록 보상은 대리 신호: 국소 오차 변화의 부호 일치 98.9%지만 큰 가우시안은 효과가 창 밖으로 번져 커짐, 가림 미처리, 창 크기 하나",
                             "MSE형 보상은 LPIPS를 일부 희생 (m=0.9에선 블록 보상 정책 3종과 장면 PSNR 보상 GRPO·PPO가 colvar보다 +0.003~+0.008 나쁨)",
                             "장면 보상 기준선(EMA 계수, PPO epoch 등)은 따로 탐색하지 않음 · lr·G 실험은 서버 run이라 기기 차이와 분리 안 됨",
                             "학습은 RE10K 385장면 · 학습 예산 하나(m=0.75). 평가 RE10K 130장면 + DTU 15 scan(재학습 없음)",
                             "cuDNN 역전파 비결정성 → 모든 결과를 시드 평균 + 신뢰구간으로 보고"],
     size=13, color=INK2, spacing=8)
box(s, 6.8, 1.5, 5.9, 4.6, fill=BLUE_T)
text(s, 7.1, 1.7, 5.4, 0.4, "다음 단계 (미검증 제안)", size=18, bold=True, color=BLUE)
text(s, 7.1, 2.25, 5.4, 3.8, ["병합 후 색·opacity 재조정 등 더 나은 병합 연산 (근사 오라클도 원본보다 1.7 dB 낮음)",
                             "블록 보상에 깊이 기반 가림 판정", "target 포즈 또는 view 간 특징을 정책 입력에 추가",
                             "예산 m을 장면마다 고르는 이산 결정"],
     size=13, color=INK2, spacing=8)

# 22 verification + reproduce -------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); bg(s, INK); n += 1
text(s, 0.8, 0.6, 11, 0.8, "검증 · 재현 · 산출물", size=30, bold=True, color=WHITE)
text(s, 0.8, 1.55, 5.9, 5.0, [[("검증", {"bold": True, "color": WHITE})],
                            "test_core.py 14개: 블록 순서 · 병합 개수 · 예산 · 표준화의 순위 보존 · log-prob · 블록 보상 함수 · top-k · 세 추정량의 어드밴티지 · PPO surrogate·갱신 횟수 · 실제 장면 투영",
                            "test_integrity.py 18개: run 완료 판정 · 평가 캐시 · 표의 완전성·출처 검사 · partial 표",
                            "학습 매 step 예산 assert, 테스트는 정확히 top-75%",
                            "130장면 평가의 앞 40장면 = 학습 중 평가와 비트 단위 일치 (표를 만들 때마다 검사)",
                            "렌더는 결정적, 학습은 cuDNN 비결정적 → 시드 5개",
                            [("학습 · 평가", {"bold": True, "color": WHITE})],
                            "python grpo.py --mode lgrpo --seed 0",
                            "python eval130.py → summarize130.py · eval_budget.py"],
     size=13, color=ICE, spacing=5)
text(s, 7.2, 1.55, 5.4, 5.0, [[("저장소 구성", {"bold": True, "color": WHITE})],
                            "README.md: 설치 · 데이터 · 실행 · 모델 다운로드", "REPORT.md: 보고서", "grpo.py · merge.py · common.py: 학습 코드",
                            "runs/*.json: 학습 곡선 + 장면별 지표", "학습된 정책(.pt): README의 다운로드 링크",
                            "figs/: 그림 13장 · docs/: 이 발표 자료",
                            [("github.com/ohohtani/rl-gaussian-budget", {"bold": True, "color": WHITE})]], size=13, color=ICE, spacing=5)
text(s, 0.8, 6.75, 11.5, 0.4, "MVSplat (Chen et al., ECCV 2024) · RE10K (Zhou et al., 2018) · diff-gaussian-rasterization (Kerbl et al., 2023) · GRPO (Shao et al., 2024) · PPO (Schulman et al., 2017)",
     size=10, color=ICE)

import datetime
cp = prs.core_properties                     # python-pptx's template carries its own author and 2013 dates otherwise
cp.title = "가우시안 예산 배분 RL"; cp.author = ""; cp.last_modified_by = ""; cp.comments = ""
cp.created = cp.modified = datetime.datetime.now().replace(microsecond=0); cp.revision = 1
os.makedirs(os.path.dirname(OUT), exist_ok=True)
prs.save(OUT); print("saved", OUT, "slides", n)
