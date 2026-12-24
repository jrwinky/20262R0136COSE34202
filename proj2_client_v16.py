#!/usr/bin/env python3
"""Proj2 student skeleton: one program, one student account.

    python -m pip install requests
    python proj2_client.py --student-id YOUR_STUDENT_ID
    python proj2_client.py --student-id YOUR_STUDENT_ID --week 2

Week 1 is the default. Week 2 opens on 23 October 2026, 00:00 KST.
To test both networks, run the same file in two terminals, one per week.

Edit only the Algorithm class. Each teammate runs their own copy on their own
computer, and teammates may use different algorithms. All teammates must keep
running their programs until the 1,000-round attempt finishes.

For each round, the client calls choose_bid(observation), submits your bid,
waits for all teammates, then calls on_result(result) with your feedback.
The same Algorithm object is reused: store values on self to remember them
between rounds. Login, requests, waiting and retries are handled for you.
"""
import argparse
import time

import requests


# ---------- Your work: edit the methods in this class ----------
# 측정해 둔 환경 정보 (연습 bandwidth 1,000라운드씩 측정, 실전도 같은 분포)
#  Week 1: W는 매 라운드 독립, 85~115
#  Week 2: 좋은 구간(W 141~215)과 나쁜 구간(W 0~54)이 번갈아 옴, 구간 길이 3~8
#  -> 세 경우의 W 범위가 겹치지 않는다
# 이 코드는 다른 팀원이 얼마를 보내는지 모르는 상태에서
# 내 bid / delivered / lost 피드백과 위 분포만 보고 다음 bid를 정한다.
# 주차(Week 1/2)도 실행 인자로 받지 않고 결과를 보고 판별한다 (Algorithm 클래스 밖은 수정하지 않음).
# v14: Week 2를 2라운드에 확인, Week 2 좋은 구간의 팀 합계를 결과 기록으로 추정해 176에 맞춤
import math
import random

# Week 1 W 분포: 85, 86, ..., 115 각각 나온 횟수
W1_HIST = [3, 3, 2, 7, 7, 6, 15, 20, 35, 49, 58, 47, 70, 64, 79, 82,
           71, 68, 59, 58, 52, 43, 29, 24, 10, 17, 7, 6, 5, 0, 4]
W1_LOW = 85
# Week 2 좋은 구간 W 분포: 141, 142, ..., 215 각각 나온 횟수
GOOD_COUNT = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 2, 3, 0, 4, 5, 4, 0, 7, 6, 5, 9,
              9, 6, 11, 14, 13, 13, 11, 16, 15, 12, 18, 10, 19, 16, 17, 19, 19, 13, 14, 10, 10,
              13, 14, 11, 8, 6, 16, 9, 12, 13, 7, 8, 6, 8, 3, 6, 3, 0, 2, 3, 5, 2, 1, 1, 2, 2, 1]
GOOD_LOW = 141
# Week 2 나쁜 구간 W 분포: 0, 1, ..., 54 각각 나온 횟수
BAD_COUNT = [56, 10, 5, 6, 9, 11, 10, 10, 15, 24, 5, 12, 22, 16, 19, 14, 20, 14, 12, 14, 8, 16,
             15, 12, 16, 20, 8, 9, 10, 10, 14, 6, 4, 3, 4, 2, 10, 4, 5, 2, 2, 3, 3, 1, 0, 3, 3,
             1, 1, 1, 1, 0, 0, 0, 1]
# 구간 길이: 측정한 190개 구간(좋은 95 + 나쁜 95)이 3 = 50개, 4 = 24, 5 = 30, 6 = 29, 7 = 26, 8 = 31개
#  (좋은 구간과 나쁜 구간의 길이 분포가 같다고 보고 합쳐서 셈)
# 구간이 a라운드째까지 이어졌을 때 그 라운드로 끝날 확률 (인덱스 = a)
#  a=3: 50/190, a=4: 24/140, a=5: 30/116, a=6: 29/86, a=7: 26/57, a=8: 1
HAZARD = [0, 0, 0, 50 / 190, 24 / 140, 30 / 116, 29 / 86, 26 / 57, 1.0]


def w1_prob(w):
    # Week 1에서 W가 정확히 w일 확률 (80~120 범위에 0.5씩 더해서 0이 안 되게)
    if w < 80 or w > 120:
        return 0.0
    count = 0.5
    if W1_LOW <= w < W1_LOW + len(W1_HIST):
        count += W1_HIST[w - W1_LOW]
    return count / (sum(W1_HIST) + 0.5 * 41)


def w1_outcomes(my_bid, others_total):
    # Week 1에서 내 bid와 '나머지 전체 bid 합'이 주어졌을 때, 서버 규칙으로 계산한 내 결과의 분포
    #  결과: "ok"(다 도착) 또는 넘쳤을 때 (delivered, penalty)
    #  나머지가 몇 명이고 각각 얼마인지는 모른다. penalty 계산에만 필요하므로
    #  '나와 비슷한 크기로 보낸 사람들'로 보고 (사람 수 = 나머지 합 / 내 bid),
    #  크기가 고른 경우 / 조금 퍼진 경우 / 많이 퍼진 경우를 섞는다
    result = {}
    others_count = max(1, int(others_total / my_bid + 0.5))
    base = [others_total // others_count + (1 if i < others_total % others_count else 0)
            for i in range(others_count)]
    for weight, spread in ((0.4, 0), (0.3, 1), (0.3, 3)):
        others = []
        for i in range(others_count):
            shift = 0
            if others_count > 1:
                shift = int(round(spread * (2 * i / (others_count - 1) - 1)))
            others.append(max(0, base[i] + shift))
        bids = [my_bid] + others
        team = sum(bids)
        for w in range(80, 121):
            p = w1_prob(w)
            if p <= 0:
                continue
            if team <= w:
                key = "ok"
            else:
                delivered = [b * w // team for b in bids]
                lost = team - sum(delivered)
                key = (delivered[0], math.floor(1.5 * lost * my_bid / team + 0.5))
            result[key] = result.get(key, 0.0) + weight * p
    return result


def good_total_for_loss(loss):
    # 좋은 구간에서 넘치는 라운드 비율이 loss가 되는 총 부하 (W 분포에서 계산)
    total = sum(GOOD_COUNT)
    below = 0
    for k in range(len(GOOD_COUNT)):
        below += GOOD_COUNT[k]
        if below / total >= loss:
            return GOOD_LOW + k + 1
    return GOOD_LOW + len(GOOD_COUNT)


def count_at_least(counts, low, x):
    # 개수표에서 W >= x 일 확률
    total = 0
    for k in range(len(counts)):
        if low + k >= x:
            total += counts[k]
    return total / sum(counts)


def team_net(team, w, people):
    # 총 부하 team을 people명이 똑같이 나눠 보냈을 때 서버 규칙으로 계산한 전체 순배달
    if team <= 0:
        return 0
    if team <= w:
        return team
    bids = []
    for i in range(people):
        b = team // people
        if i < team % people:
            b += 1
        bids.append(b)
    delivered = [min(b * w // team, b) for b in bids]
    lost = team - sum(delivered)
    penalty = [math.floor(1.5 * lost * b / team + 0.5) for b in bids]
    return sum(delivered) - sum(penalty)


def expected_net(counts, low, team, people):
    # 개수표의 W 분포에서 전체 순배달 기댓값
    total = 0.0
    for k in range(len(counts)):
        if counts[k] > 0:
            total += counts[k] * team_net(team, low + k, people)
    return total / sum(counts)


class Algorithm:
    def __init__(self):
        # ---------- 공통 ----------
        # 팀 인원은 1라운드 초기 bid를 정하는 데에만 쓴다 (조교님 답변으로 허용된 범위).
        # 그 뒤로는 팀원이 몇 명인지, 얼마를 보내는지는 가정하지 않고 내 피드백으로만 조절한다.
        self.min_bid = 1
        self.round_up_at = random.random()   # 소수 부분이 이 값보다 크면 올림 (사람마다 다르게)
        self.mode = "first"            # "first"(1라운드) / "week1" / "week2"
        self.spec_workload = 20000
        self.first_bid = 19.3          # 1라운드 전 기본값 (choose_bid에서 내 양으로 다시 계산)
        self.probe_bid = 15            # 나중에 Week 1을 다시 시작할 때 처음 보내 볼 bid
        self.switch_need = 3           # Week 2 -> Week 1로 되돌릴 때 필요한 연속 신호 수
        self.switch_count = 0          # (누가 한 번 크게 보내서 생긴 착각을 막기 위해)
        # 주차 판별은 delivered/bid(= W / 총 부하)만 본다 -> 다른 사람이 얼마를 보내든 상관없음
        #  Week 1: W >= 85 이므로 비율이 0.5 아래로 가려면 총 부하가 170을 넘어야 함 (사실상 없음)
        #  Week 2 나쁜 구간: W가 대부분 40 미만이라 비율이 0.5 아래로 쉽게 떨어짐
        self.week2_ratio = 0.5         # 넘쳤을 때 비율이 이보다 작으면 나쁜 구간 신호
        self.week2_window = 8          # 최근 이만큼의 라운드 중
        self.week2_need = 2            # 나쁜 구간 신호가 이만큼 나오면 Week 2로 바꿈
        self.week2_sure_ratio = 0.3    # 비율이 이보다 작으면 한 번만으로 Week 2 (Week 1이면 총 부하가 280을 넘어야 나옴)
        self.recent_signal = []        # 최근 라운드마다 신호였으면 1, 아니면 0
        self.bad_ratio = 0.45          # Week 2에서 비율이 이보다 작으면 확실히 나쁜 구간
        self.week1_low = 0.45          # Week 2에서 크게 보냈는데 비율이 이 범위면 Week 1 신호
        self.week1_high = 0.8          #  (좋은 구간에서 살짝 넘치면 0.8 이상, 나쁜 구간이면 0.3 이하)
        self.week1_quiet = 25          # 그리고 이만큼 동안 나쁜 구간 신호가 한 번도 없어야 Week 1로 봄
        self.since_bad = 0             #  (진짜 Week 2면 구간이 바뀔 때마다 큰 손실이 나옴)
        # Week 2를 일찍 알아보기: 1라운드에 안 넘쳤으면(Week 1이면 약 75%, Week 2 좋은 구간이면 항상)
        #  2라운드에 직전 bid의 1.25배를 한 번 보내 본다 (팀 합계 약 121)
        #   Week 1: W가 115를 넘지 않으므로 반드시 넘침 -> Week 1 확정 (이 라운드는 추정에 쓰지 않음)
        #   Week 2 좋은 구간: W >= 141 이므로 안 넘침 -> 바로 Week 2
        #  (확인 없이 Week 1로 시작하면 첫 나쁜 구간이 올 때까지 평균 5라운드 넘게 좋은 구간을 작게 보냈음)
        self.probe_factor = 1.25
        self.probe_next = False        # 다음 라운드에 확인용으로 보낼지
        self.probe_round = False       # 이번 라운드가 확인용인지
        self.probation = False         # 확인으로 Week 2에 들어온 뒤 나쁜 구간 신호를 아직 못 봄
        self.probation_bigs = 0        # 그동안 크게 보낸 횟수
        self.probation_len = 30        # 나쁜 구간 신호 없이 이만큼 지나면 사실은 Week 1
                                       #  (진짜 Week 2면 나쁜 구간이 길어야 16라운드마다 오고, 그때 큰 손실이 보임)
        self.saved_rate = 0.0          # 되돌아갈 때 쓸 Week 1 수준
        self.team_guess = 0            # 이번 라운드 총 부하 추정 (Week 2에서 씀: 내 bid x 추정 배수)
        self.capped = False

        # ---------- Week 1: 결과를 모아 총 부하 추정 -> 목표 총 부하에 맞게 내 bid 조정 ----------
        #  (총 부하 = 모든 사람 bid의 합. 내 결과(delivered, penalty)로 추정한다)
        self.target_team = 95          # W1 분포에서 남는 양이 가장 적은 총 부하
        self.team_low = 96             # 추정 총 부하가 이 범위(96~97)면 그대로 둔다
        self.team_high = 97            #  (95나 98이면 400~500 손해, 96과 97은 거의 같음)
        self.check_min = 30            # 이 범위에서 무작위로 정한 라운드마다 지금까지 모은 결과로 추정
        self.check_max = 50            #  (같은 bid를 낸 사람은 피드백이 같으므로, 시점이 달라야 동시에 움직이지 않음)
        self.check_len = 40
        self.move_start = 0.010         # 처음 움직이는 폭 (내 bid의 1%)
        self.move_min = 0.0015
        self.move_up = 1.5             # 같은 방향 조정이 2번 넘게 이어지면 폭에 곱하는 값
        self.move_max = 0.03
        self.same_dir = 0
        self.move = self.move_start
        self.last_dir = 0              # 직전에 올렸으면 1, 내렸으면 -1
        self.big_gap = 3               # 추정이 이만큼 이상 벗어나면 비율대로 한 번에 맞춤
        self.drop_n = 35               # 이만큼 연속 안 넘치면 누가 끝나 자리가 크게 빈 것
                                       #  (총 부하 94~95에서도 우연히 이럴 확률은 0.4% 이하)
        self.drop_step = 0.25          # 그때 한 번에 올려 보는 비율
        self.revert_ratio = 0.88       # 올린 직후 넘쳤는데 비율이 이보다 낮으면 빈자리가 아니었던 것 -> 되돌림
        self.revert_watch = 0          #  (25% 넘게 올라간 상태면 비율이 대략 0.8~0.85)
        self.revert_len = 5
        self.before_drop = 0.0         # 올리기 직전 값 (되돌릴 때 씀)
        # 처음 시작할 때와 자리가 빈 뒤에는 '넘칠 때까지 조금씩 올려 보기'
        #  넘친 순간까지의 결과로 '총 부하 / 내 bid'를 추정해서 목표에 한 번에 맞춘다
        self.ramp = False
        self.ramp_first = 1.2         # 1라운드(작은 시험) 뒤 처음 한 번 올리는 비율
        self.ramp_step = 0.02          # 그 뒤 넘칠 때까지 라운드마다 올리는 비율
        self.ramp_obs = []             # 올려 보는 동안의 (내 bid, 결과)
        self.settle = 0                # 맞춘 뒤 남은 확인 라운드 수
        self.settle_len = 20           # 맞춘 수준에서 이만큼 더 모아 배수를 다시 추정

        self.no_loss_step = 0.05       # 추정 구간에 손실이 하나도 없을 때 올리는 비율
        self.no_loss_streak = 0
        self.max_hold = 200            # 목표 범위여도 이만큼 지나면 모은 결과를 비우고 새로 모음
                                       # (누가 끝나 총 부하가 바뀌어도 오래된 결과에 묶이지 않게)
        self.jump_ratio = 0.65         # delivered/bid가 이보다 작으면 바로 비율대로 맞춤
        self.margin = 0.97
        self.rate = self.first_bid     # 지금 내 bid 수준 (소수)
        self.block_count = 0           # 이번 구간 라운드 수
        self.block_loss = 0            # 이번 구간에서 넘친 라운드 수
        self.block_obs = []            # 최근 (내 bid, 결과) 기록 -> 다른 사람 bid 합을 추정
        self.obs_window = 100          # 추정에 쓰는 최근 라운드 수 (그 사이 다른 사람 bid가 바뀌었을 수 있어서)
        self.outcome_cache = {}
        # 마감 맞추기: 지금 수준(rate)으로 보내면 마감 전에 내 데이터가 끝나는 경우
        #  남은 라운드에 고르게 나눠 보낸다 -> 내가 일찍 끝나 갑자기 자리가 비는 것을 막음
        self.total_rounds = 1000
        self.pace_eff = 0.95           # 보낸 양 중 실제로 줄어드는 비율 (손실·패널티 감안)
        self.paced = False
        self.pace_drop = 0.02          # 마감 맞추기로 줄일 때 한 라운드에 줄이는 최대 폭
                                       #  (한 번에 줄이면 다른 사람들이 빈자리를 늦게 채우므로 천천히)
        self.pace_level = None         # 마감 맞추기 중인 현재 수준
        self.pace_start = None         # 마감 맞추기가 처음 걸린 라운드
        self.pace_early = 100          # 이 라운드 전에 걸렸으면 처음 양 자체가 작은 것 -> 천천히 줄이고,
                                       # 늦게 걸렸으면(남보다 많이 보내 앞서 나감) 바로 맞춘다

        # ---------- Week 2: 지금 좋은 구간일 확률을 추적 ----------
        self.big_rate = 30.0           # 좋은 구간에서 크게 보낼 때 내 bid (작게 시작해 넘칠 때까지 올림)
        self.big_ramp = True           # 아직 좋은 구간에서 한 번도 안 넘쳤으면 빨리 올림
        self.big_ramp_step = 0.10
        # 처음 넘친 뒤에는 '팀 합계 / 내 bid' 배수 m을 좋은 구간 결과로 추정해서
        #  big_rate = 176 / m 으로 정한다 (176 = 좋은 구간에서 기대 순배달이 가장 큰 팀 합계)
        #  (전에는 넘치면 3% 내리고 안 넘치면 1% 올리는 방식이라 팀 합계가 평균 173, 표준편차 5로 흔들렸음)
        self.big_obs = []              # 좋은 구간에서 크게 보낸 라운드의 (내 bid, 결과: "ok" 또는 delivered)
        self.big_obs_max = 400
        self.big_min = 5.0
        # 좋은 구간 W가 x 이상일 확률표 (개수표에서 계산)
        self.good_ge = []
        total = sum(GOOD_COUNT)
        for x in range(0, 1001):
            n = 0
            for k in range(len(GOOD_COUNT)):
                if GOOD_LOW + k >= x:
                    n += GOOD_COUNT[k]
            self.good_ge.append(n / total)
        self.big_target_loss = 0.25    # 좋은 구간에서 넘치는 비율이 이만큼인 팀 합계(176)를 목표로
        # 작게/확인용으로 보낼 때 고를 수 있는 총 부하 후보 (내 bid = 후보 / 추정 배수)
        self.small_teams = [5, 8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 30, 33, 36, 40, 45, 50, 55, 60]
        self.big_levels = [0.85, 0.93, 1.0]   # 크게 보낼 때 big_rate에 곱할 수 있는 값
        self.big_total = good_total_for_loss(self.big_target_loss)
        self.big_level = 1.0           # 이번 라운드에 고른 큰 bid 수준
        self.value_cache = {}          # 총 부하별 기대 순배달 계산 결과
        self.choice_cache = {}         # 같은 확률 상태에서 이미 계산한 선택
        # good[a] / bad[a]: 지금 좋은(나쁜) 구간 a라운드째일 확률
        self.good = [0.0] * 9
        self.bad = [0.0] * 9
        self.next_good = [0.0] * 9
        self.next_bad = [0.0] * 9
        self.last_big = False          # 이번 라운드에 크게 보냈는지

    # ---------- 정수 bid 만들기 ----------
    def to_int(self, target):
        bid = int(target)
        if target - bid > self.round_up_at:
            bid = bid + 1
        if bid < self.min_bid:
            bid = self.min_bid
        return bid

    # ---------- bid 정하기 ----------
    def choose_bid(self, observation: dict) -> int:
        remaining = observation["player"]["remaining"]
        self.paced = False
        if self.mode == "first":
            # 1라운드 초기값 (넘치는 모양으로 주차도 판별)
            # 내 데이터 양에 따라 조금 다르게 시작 (명세 양의 ±10% 안이면 같게, 적으면 제곱근만큼만 줄임)
            weight = remaining / self.spec_workload
            if weight < 1.0:
                weight = math.sqrt(weight)
            if abs(weight - 1.0) <= 0.10 + 1e-12:
                weight = 1.0
            self.first_bid = self.first_bid * weight
            bid = self.to_int(self.first_bid)
        elif self.mode == "week1" and self.probe_next:
            # 2라운드 확인용: 직전 bid의 1.25배
            self.probe_next = False
            self.probe_round = True
            bid = self.to_int(self.rate * self.probe_factor)
        elif self.mode == "week1":
            bid = self.to_int(self.rate)
            round_now = observation.get("round")
            rounds_left = 0
            if round_now is not None:
                rounds_left = self.total_rounds - round_now + 1
            # 지금 수준(rate)으로 보내면 라운드당 약 rate x pace_eff 만큼 줄어든다
            if rounds_left > 0 and not self.ramp and remaining < self.rate * self.pace_eff * rounds_left:
                if self.pace_start is None:
                    self.pace_start = round_now
                pace = remaining / (rounds_left * self.pace_eff)
                if self.pace_level is None:
                    self.pace_level = self.rate
                # 처음 양이 작은 사람: 목표(pace)까지 한 라운드에 pace_drop씩만 내려간다
                drop = self.pace_drop
                if self.pace_start > self.pace_early:
                    drop = 1000.0               # 앞서 나간 경우: 바로 맞춤
                level = self.pace_level - drop
                if level < pace:
                    level = pace
                if level > self.rate:
                    level = self.rate
                self.pace_level = level
                if bid > level:
                    # 이대로면 마감 전에 끝남: 끝까지 고르게 보내도록 줄인다
                    bid = self.to_int(level)
                    if self.rate > level:
                        self.rate = level
                    self.paced = True
        else:
            bid = self.choose_week2()
        self.capped = False
        if bid > remaining:
            bid = remaining
            self.capped = True
        self.team_guess = bid * self.load()
        return bid

    def choose_week2(self):
        # 지난 라운드까지의 확률로 이번 라운드 상태를 예측
        self.predict()
        team = self.choose_team(self.next_good, self.next_bad)
        self.last_big = False
        for f in self.big_levels:
            if team == int(self.big_ref() * f + 0.5):
                # 크게 보냄: 실제 양은 피드백으로 조절된 내 big_rate 기준
                self.last_big = True
                self.big_level = f
                return self.to_int(self.big_rate * f)
        return self.to_int(team / self.load())

    def load(self):
        # 총 부하 / 내 bid 배수: big_rate = big_total / (추정 배수) 로 정하므로 거꾸로 계산하면 배수가 나온다
        #  (처음 올려 보는 동안에는 대략적인 값)
        m = self.big_total / self.big_rate
        if m < 1.0:
            m = 1.0
        return m

    def people(self):
        # 기대 순배달 계산(반올림 효과)용: 나와 비슷하게 보내는 사람이 몇 명분인지
        return max(1, int(self.load() + 0.5))

    # ---------- Week 2: 2라운드 내다보고 총 부하 고르기 ----------
    def team_values(self, team):
        # 총 부하 team의 (좋은 구간 기대 순배달, 나쁜 구간 기대 순배달,
        #                좋은 구간에서 안 넘칠 확률, 나쁜 구간에서 안 넘칠 확률)
        people = self.people()
        key = (team, people)
        if key not in self.value_cache:
            self.value_cache[key] = (
                expected_net(GOOD_COUNT, GOOD_LOW, team, people),
                expected_net(BAD_COUNT, 0, team, people),
                count_at_least(GOOD_COUNT, GOOD_LOW, team),
                count_at_least(BAD_COUNT, 0, team))
        return self.value_cache[key]

    def big_ref(self):
        # 지금 크게 보내면 될 총 부하 추정 = 내 big_rate x 배수
        return self.big_rate * self.load()

    def candidates(self):
        # 작게 보내는 후보들 + 크게 보내는 후보 3가지 (구간이 끝날 것 같으면 조금 줄여 보낼 수 있게)
        return self.small_teams + [int(self.big_ref() * f + 0.5) for f in self.big_levels]

    def best_now(self, good, bad):
        # 이 확률 상태에서 이번 라운드만 볼 때 가장 좋은 기대 순배달
        p_good = sum(good)
        p_bad = sum(bad)
        best = None
        for team in self.candidates():
            v_good, v_bad, ok_good, ok_bad = self.team_values(team)
            v = p_good * v_good + p_bad * v_bad
            if best is None or v > best:
                best = v
        return best

    def choose_team(self, good, bad):
        # 점수 = 이번 라운드 기대 순배달
        #      + 이번 결과를 본 뒤 다음 라운드에 얻을 수 있는 최선의 기대 순배달
        # -> 이번에 조금 손해 보더라도 다음 라운드를 잘 정할 수 있게 하는 bid(확인용)도 고르게 됨
        key = tuple(round(x, 3) for x in good + bad) + (int(self.big_ref() + 0.5), self.people())
        if key in self.choice_cache:
            return self.choice_cache[key]
        p_good = sum(good)
        p_bad = sum(bad)
        best_team = 0
        best_score = None
        for team in self.candidates():
            v_good, v_bad, ok_good, ok_bad = self.team_values(team)
            score = p_good * v_good + p_bad * v_bad
            # 결과 1: 안 넘침
            p = p_good * ok_good + p_bad * ok_bad
            if p > 1e-9:
                g2 = [x * ok_good / p for x in good]
                b2 = [x * ok_bad / p for x in bad]
                ng, nb = self.predict_from(g2, b2)
                score += p * self.best_now(ng, nb)
            # 결과 2: 넘침, 좋은 구간이었음
            p = p_good * (1 - ok_good)
            if p > 1e-9:
                ng, nb = self.predict_from([x / p_good for x in good], [0.0] * 9)
                score += p * self.best_now(ng, nb)
            # 결과 3: 넘침, 나쁜 구간이었음
            p = p_bad * (1 - ok_bad)
            if p > 1e-9:
                ng, nb = self.predict_from([0.0] * 9, [x / p_bad for x in bad])
                score += p * self.best_now(ng, nb)
            if best_score is None or score > best_score:
                best_score = score
                best_team = team
        self.choice_cache[key] = best_team
        return best_team

    def predict(self):
        self.next_good, self.next_bad = self.predict_from(self.good, self.bad)

    def predict_from(self, good, bad):
        # 각 구간이 HAZARD 확률로 끝나고 반대 구간 1라운드째로 넘어간다
        next_good = [0.0] * 9
        next_bad = [0.0] * 9
        for a in range(1, 9):
            h = HAZARD[a]
            next_good[1] += bad[a] * h
            next_bad[1] += good[a] * h
            if a < 8:
                next_good[a + 1] += good[a] * (1 - h)
                next_bad[a + 1] += bad[a] * (1 - h)
        return next_good, next_bad

    # ---------- 모드 바꾸기 ----------
    def start_week1(self, first=False):
        self.mode = "week1"
        if first:
            # 1라운드 초기값에서 바로 시작 (이후는 피드백으로만 조절)
            self.rate = self.first_bid
            self.ramp = False
            self.settle = 0
            self.reset_block()
        else:
            # Week 2로 봤다가 되돌아온 경우: 작게 시작해 넘칠 때까지 올려 본다
            self.rate = self.probe_bid
            self.start_ramp()

    def start_ramp(self):
        # 넘칠 때까지 조금씩 올려 보기 시작
        self.ramp = True
        self.ramp_obs = []
        self.settle = 0
        self.move = self.move_start
        self.last_dir = 0
        self.reset_block()

    def start_week2(self, is_good):
        self.mode = "week2"
        self.since_bad = 0
        self.good = [0.0] * 9
        self.bad = [0.0] * 9
        if is_good:
            self.good[1] = 1.0
        else:
            self.bad[1] = 1.0

    def reset_block(self):
        # 다음 추정까지 모을 라운드 수를 사람마다 무작위로 (30~50)
        #  같은 bid를 낸 사람은 피드백이 똑같아서, 주기가 같으면 동시에 같은 방향으로 움직여
        #  총 부하가 한 번에 2~3씩 뛴다 -> 시점을 흩어 한 명씩 움직이게 함
        self.check_len = random.randint(self.check_min, self.check_max)
        self.block_count = 0
        self.block_loss = 0
        self.block_obs = []

    # ---------- 결과 반영 ----------
    def on_result(self, result: dict) -> None:
        bid = result["bid"]
        delivered = result["delivered"]
        lost = result["lost"] > 0
        if bid == 0:
            if self.mode == "week2":
                self.good = self.next_good
                self.bad = self.next_bad
            return
        ratio = delivered / bid
        w_guess = ratio * self.team_guess       # 넘쳤을 때 W 추정 (비율 x 추정 총 부하)

        if self.mode == "first":
            if lost and ratio < self.week2_ratio:
                # Week 1에서 비율이 0.5 아래로 가려면 총 부하가 170을 넘어야 한다 (W >= 85)
                #  -> 1라운드부터 이렇게 크게 넘치면 Week 2 나쁜 구간
                self.start_week2(False)
                return
            # 아니면 일단 Week 1로 보고 시작한다
            self.start_week1(first=True)
            if not lost:
                # 안 넘침: Week 1인지 Week 2 좋은 구간인지 모름 -> 다음 라운드에 확인
                self.probe_next = True

        if self.mode == "week1" and self.probe_round:
            self.probe_round = False
            if not lost:
                # 1.25배로 보냈는데도 안 넘침 -> Week 2 좋은 구간 (1라운드부터 이어진 2라운드째)
                self.saved_rate = self.rate
                self.start_week2(True)
                self.good = [0.0] * 9
                self.good[2] = 1.0
                self.probation = True
                self.probation_bigs = 0
            elif ratio < self.week2_ratio:
                self.start_week2(False)
            # 넘쳤고 비율이 Week 1 범위면 Week 1 확정 (일부러 크게 보낸 라운드라 추정에는 쓰지 않음)
            return

        if self.mode == "week1":
            signal = 0
            if lost and ratio < self.week2_ratio:
                signal = 1                      # Week 1에서는 거의 안 나오는 큰 손실
            self.recent_signal.append(signal)
            if len(self.recent_signal) > self.week2_window:
                self.recent_signal.pop(0)
            if sum(self.recent_signal) >= self.week2_need or (lost and ratio < self.week2_sure_ratio):
                # 짧은 시간에 큰 손실이 여러 번 -> Week 2 나쁜 구간
                self.start_week2(False)
                self.bad = [0.0] * 9
                self.bad[2] = 1.0               # 나쁜 구간 2라운드째쯤으로 봄
                self.recent_signal = []
                return
            if signal == 0:
                self.update_week1(bid, delivered, lost, ratio, result["penalty"])
            return

        if lost and ratio < self.bad_ratio:
            self.since_bad = 0
            self.probation = False      # 나쁜 구간을 봤으므로 진짜 Week 2
        else:
            self.since_bad += 1
        if self.probation:
            # 확인으로 Week 2에 들어온 직후 (팀원이 다른 방식이라 확인이 틀렸을 수도 있음)
            #  - 처음 두 번 크게 보낸 라운드에서 넘침: 진짜 좋은 구간이면 이때 합계가 150~165라 거의 안 넘침
            #  - 나쁜 구간 신호 없이 probation_len 라운드: 진짜 Week 2에서는 거의 없는 일
            #  -> 사실은 Week 1로 보고 확인 전 수준으로 돌아간다
            wrong = False
            if self.last_big:
                if lost and self.probation_bigs < 2:
                    wrong = True
                self.probation_bigs += 1
            if self.since_bad >= self.probation_len:
                wrong = True
            if wrong:
                self.mode = "week1"
                self.rate = self.saved_rate
                self.ramp = False
                self.settle = 0
                self.probation = False
                self.recent_signal = []
                self.reset_block()
                return
        if (lost and self.last_big and self.week1_low <= ratio <= self.week1_high
                and self.since_bad >= self.week1_quiet):
            # 크게 보냈는데 좋은 구간도 나쁜 구간도 아닌 넘침 -> 사실은 Week 1일 수 있음
            self.switch_count += 1
            if self.switch_count >= self.switch_need:
                self.start_week1()
                self.switch_count = 0
                return
        else:
            self.switch_count = 0
        self.update_week2(lost, ratio, w_guess, bid, delivered)

    def update_week2(self, lost, ratio, w_guess, bid, delivered):
        # 이번 결과가 좋은 구간 / 나쁜 구간에서 나올 가능성
        B = self.team_guess
        was_big = self.last_big
        if not lost:
            if self.last_big:
                # 크게 보낸 라운드: 추정한 총 부하 기준
                like_good = count_at_least(GOOD_COUNT, GOOD_LOW, int(self.big_ref() * self.big_level + 0.5))
            else:
                like_good = count_at_least(GOOD_COUNT, GOOD_LOW, B)
            like_bad = count_at_least(BAD_COUNT, 0, B)
        else:
            if ratio < self.bad_ratio:
                is_good = False                 # 좋은 구간이면 이렇게 크게 넘칠 수 없음
            elif self.last_big:
                is_good = True                  # 크게 보내서 살짝 넘침: 좋은 구간
            else:
                is_good = w_guess >= 100        # 작게 보냈는데 넘침: 대부분 나쁜 구간
            if is_good:
                like_good = 1.0
                like_bad = 0.001
            else:
                like_good = 0.001
                like_bad = 1.0
        total = 0.0
        for a in range(1, 9):
            self.next_good[a] = self.next_good[a] * like_good
            self.next_bad[a] = self.next_bad[a] * like_bad
            total += self.next_good[a] + self.next_bad[a]
        if total <= 0:
            # 예상 밖의 결과: 좋은/나쁜 구간 1라운드째로 다시 시작
            self.start_week2(not lost)
            return
        for a in range(1, 9):
            self.good[a] = self.next_good[a] / total
            self.bad[a] = self.next_bad[a] / total

        # 크게 보낸 라운드에서 크게 넘치지 않았으면 좋은 구간이었던 것 (나쁜 구간이면 W <= 54라 비율이 0.45 아래)
        #  -> 이 결과를 모아 '팀 합계 / 내 bid' 배수를 추정하고, 좋은 구간 팀 합계가 176이 되게 내 big_rate를 정한다
        good_round = was_big and not (lost and ratio < self.bad_ratio)
        if not good_round:
            return
        if lost:
            self.big_obs.append((bid, delivered))
        else:
            self.big_obs.append((bid, "ok"))
        if len(self.big_obs) > self.big_obs_max:
            self.big_obs.pop(0)
        if self.big_ramp:
            if not lost:
                # 아직 한 번도 안 넘침: 위쪽 한계를 모르므로 빨리 올려 본다
                if not self.capped:
                    self.big_rate = self.big_rate * (1 + self.big_ramp_step)
                return
            self.big_ramp = False
        m = self.estimate_mult()
        self.big_rate = self.big_total / m
        if self.big_rate < self.big_min:
            self.big_rate = self.big_min

    def big_prob(self, bid, key, team):
        # 좋은 구간에서 팀 합계가 team, 내 bid가 bid일 때 결과 key가 나올 확률 (W 개수표로 계산)
        #  "ok": W >= team / 넘침: 내 delivered = floor(bid x W / team) = key -> W의 범위
        if team < 1:
            return 0.0
        if key == "ok":
            return self.good_at_least(team)
        lo = -(-key * team // bid)
        hi = -(-(key + 1) * team // bid) - 1
        if hi > team - 1:
            hi = team - 1
        if hi < lo:
            return 0.0
        return self.good_at_least(lo) - self.good_at_least(hi + 1)

    def good_at_least(self, x):
        if x < 0:
            x = 0
        if x >= len(self.good_ge):
            return 0.0
        return self.good_ge[x]

    def estimate_mult(self):
        # 기록된 (내 bid, 결과)가 가장 그럴듯하게 나오는 배수 m (팀 합계 = m x 내 bid)
        #  같은 방식의 팀원은 같은 결과를 보고 같이 움직이므로 m은 거의 그대로 유지된다
        counts = {}
        for item in self.big_obs:
            counts[item] = counts.get(item, 0) + 1
        def score(m):
            s = 0.0
            for (b, key), n in counts.items():
                s += n * math.log(self.big_prob(b, key, int(m * b + 0.5)) + 0.002)
            return s
        best_m = 1.0
        best = None
        m = 1.0
        while m <= 15.0:
            s = score(m)
            if best is None or s > best:
                best = s
                best_m = m
            m += 0.05
        center = best_m
        m = center - 0.05
        while m <= center + 0.05:
            s = score(m)
            if s > best:
                best = s
                best_m = m
            m += 0.005
        return best_m

    def update_week1(self, bid, delivered, lost, ratio, penalty):
        # 결과 기록: 넘쳤으면 (delivered, penalty), 아니면 "ok"
        #  penalty도 쓴다 (예: 19를 내고 1개 잃었는데 penalty가 2면 총 부하가 95 이하라는 뜻)
        if lost:
            key = (delivered, penalty)
        else:
            key = "ok"
        if self.settle > 0:
            # 맞춘 직후: 다들 같은 비율로 맞췄다고 보고 결과를 더 모아 배수를 다시 추정
            self.ramp_obs.append((self.rate, lost))
            self.settle -= 1
            if self.settle == 0:
                self.rate = (self.target_team + 0.5) / self.estimate_load()
                self.reset_block()
            return
        if self.ramp:
            # 올려 보는 중: 안 넘치면 계속 올린다
            self.ramp_obs.append((self.rate, lost))
            if not lost:
                if len(self.ramp_obs) == 1:
                    self.rate = self.rate * self.ramp_first
                else:
                    self.rate = self.rate * (1 + self.ramp_step)
                return
            # 처음 넘침: 지금까지의 결과로 '총 부하 / 내 bid'를 추정해 목표 총 부하에 바로 맞춘다
            #  (이후는 평소처럼 30~50라운드 결과를 모아 확인)
            self.rate = (self.target_team + 0.5) / self.estimate_load()
            self.ramp = False
            self.settle = self.settle_len
            return
        if self.revert_watch > 0:
            self.revert_watch -= 1
            if lost and ratio < self.revert_ratio:
                # 올린 직후 크게 넘침: 빈자리가 아니었다 -> 올리기 전 값으로 되돌림
                if self.rate > self.before_drop:
                    self.rate = self.before_drop
                self.revert_watch = 0
                self.reset_block()
                return
        if lost and ratio < self.jump_ratio:
            # 크게 넘침: 기다리지 않고 비율대로 바로 맞춘다
            self.rate = self.rate * ratio * self.margin
            self.reset_block()
            return
        # 다른 사람 bid 합을 추정하므로 내 bid가 바뀐 라운드도 그대로 쓸 수 있다
        self.block_obs.append((bid, key))
        if len(self.block_obs) > self.obs_window:
            self.block_obs.pop(0)               # 오래된 결과는 버림 (그 사이 다른 사람 bid가 바뀌었을 수 있음)
        if self.capped or self.paced:
            return                              # 남은 양/마감 때문에 줄인 라운드에는 조정하지 않음
        if lost:
            self.no_loss_streak = 0
        else:
            self.no_loss_streak += 1
            if self.no_loss_streak >= self.drop_n and self.pace_level is None:
                # 목표 총 부하에서는 거의 안 생기는 일: 누가 끝나 자리가 크게 비었다
                #  -> 한 번에 올려 보고, 바로 크게 넘치면 되돌린다
                #  (마감 맞추기 중인 사람은 더 보낼 여유가 없으므로 올리지 않음)
                self.before_drop = self.rate
                self.rate = self.rate * (1 + self.drop_step)
                self.no_loss_streak = 0
                self.move = self.move_start
                self.last_dir = 0
                self.reset_block()
                self.revert_watch = self.revert_len
                return
        if lost:
            self.block_loss += 1
        self.block_count += 1
        if self.block_count % self.check_len != 0:
            return
        if self.block_loss == 0:
            # 손실이 한 번도 없음: 총 부하가 W보다 작다는 것만 앎 -> 조금만 올림
            self.rate = self.rate * (1 + self.no_loss_step)
            self.reset_block()
            return
        team = self.estimate_team(bid)
        if self.team_low <= team <= self.team_high:
            # 목표 범위: 그대로 두고 결과를 계속 모은다 (너무 오래되면 비움)
            if self.block_count >= self.max_hold:
                self.reset_block()
            return
        if team < self.target_team - self.big_gap or team > self.team_high + self.big_gap:
            # 크게 벗어남: 비율대로 한 번에 맞춘다 (모두 같은 비율로 맞추면 총 부하가 목표로 감)
            factor = (self.target_team + 0.5) / team
            if factor > 1.3:
                factor = 1.3
            if factor < 0.7:
                factor = 0.7
            self.rate = self.rate * factor
            self.move = self.move_start
            self.last_dir = 0
        else:
            if team < self.team_low:
                direction = 1
            else:
                direction = -1
            if self.last_dir != 0 and direction != self.last_dir:
                self.move = self.move / 2       # 방향이 바뀌면 폭을 줄여 사이에 멈추게
                if self.move < self.move_min:
                    self.move = self.move_min
                self.same_dir = 0
            elif self.last_dir == direction:
                self.same_dir += 1
                if self.same_dir >= 2:
                    # 같은 방향 조정이 연속: 총 부하가 계속 한쪽으로 밀리는 중 -> 폭을 조금 키움
                    self.move = self.move * self.move_up
                    if self.move > self.move_max:
                        self.move = self.move_max
            self.rate = self.rate * (1 + direction * self.move)
            self.last_dir = direction
        self.reset_block()

    def estimate_team(self, bid):
        # 최근 결과가 가장 그럴듯하게 나오는 '다른 사람 bid 합' O를 찾고, 지금 내 bid를 더해 총 부하로
        #  (각 결과의 확률은 w1_outcomes: 서버 규칙 + Week 1 W 분포)
        #  모형이 완벽하지 않으므로 확률에 0.003을 더해 한두 개의 예외적인 결과에 끌려가지 않게 함
        counts = {}
        for item in self.block_obs:
            counts[item] = counts.get(item, 0) + 1
        best_o = 0
        best_score = None
        for o in range(0, 201):
            score = 0.0
            for (b, key), n in counts.items():
                score += n * math.log(self.outcome_table(b, o).get(key, 0.0) + 0.003)
            if best_score is None or score > best_score:
                best_score = score
                best_o = o
        #return bid + best_o
        estimate = bid + best_o
        
        return estimate
        # ---------------------------

    def estimate_load(self):
        # 올려 보는 동안(과 맞춘 직후)의 '넘쳤는지 여부'만으로 '총 부하 / 내 수준' 배수를 추정
        #  (넘쳤는지는 같은 라운드의 모든 사람에게 똑같이 보이는 정보라서,
        #   같은 방식으로 움직인 사람들은 같은 값을 얻는다 -> 다 같이 같은 수준으로 맞춰짐)
        best_m = 1.0
        best_score = None
        m = 1.0
        while m <= 15.0:
            score = 0.0
            for rate, lost in self.ramp_obs:
                team = int(m * rate + 0.5)
                p_ok = 0.0
                for w in range(team, 121):
                    p_ok += w1_prob(w)
                if lost:
                    score += math.log(1.0 - p_ok + 1e-6)
                else:
                    score += math.log(p_ok + 1e-6)
            if best_score is None or score > best_score:
                best_score = score
                best_m = m
            m += 0.01
        return best_m

    def outcome_table(self, b, o):
        k = (b, o)
        if k not in self.outcome_cache:
            self.outcome_cache[k] = w1_outcomes(b, o)
        return self.outcome_cache[k]


# ---------- HTTP client: leave the code below unchanged ----------
# You can implement your controller using only the class above.
# This section logs in, submits one bid per round and retrieves your feedback.
# When remaining reaches 0, it skips choose_bid() and submits 0 automatically;
# keep the program running so your team can complete all 1,000 rounds.
def run(base, student_id, password, poll_seconds=0.1, week=1):
    url = base.rstrip("/")
    if not url.endswith("/proj2"):
        url += "/proj2"
    with requests.Session() as http:
        def request(method, path, **kwargs):
            # Select the week on every request; two programs can use the same ID.
            kwargs["params"] = {**kwargs.get("params", {}), "week": week}
            # If a response is lost, retry the exact same request safely.
            while True:
                try:
                    response = http.request(method, url + path, timeout=(3, 10), **kwargs)
                    if response.status_code >= 500:
                        response.raise_for_status()
                    if not response.ok:
                        raise RuntimeError(response.json().get("error", "Request failed."))
                    return response.json()
                except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                    print(f"[{student_id}] Connection interrupted; retrying.")
                    time.sleep(1)

        request("POST", "/login", json={"student_id": student_id, "password": password})
        state = request("GET", "/api/me")
        if not state["player"]:
            raise RuntimeError("Your student ID has not been assigned to a team.")
        run_id = request("POST", "/api/ready", json={"run_id": state["run_id"]})["run_id"]
        algorithm, seen_round = Algorithm(), 0
        print(f"[{student_id}] Week {week} connected. Waiting for every teammate's own program.")

        def feedback(result):
            nonlocal seen_round
            # Polling/retries can return the same result; process it only once.
            if result["round"] <= seen_round:
                return
            algorithm.on_result(result)
            seen_round = result["round"]
            print(f"[{student_id}] R{seen_round:04d} bid={result['bid']} delivered={result['delivered']} "
                  f"lost={result['lost']} penalty={result['penalty']} left={result['after']}")

        while True:
            state = request("GET", "/api/me", params={"after_round": seen_round})
            if state["run_id"] != run_id:
                raise RuntimeError("Your team prepared another attempt. Restart your program to join it.")
            for result in state["player"]["history"]:
                # Also recover any missed feedback when joining an active run.
                feedback(result)
            if state["phase"] == "aborted":
                raise RuntimeError(state["abort_reason"] + " Restart all teammates' programs to retry.")
            if state["phase"] == "finished":
                print(f"[{student_id}] Week {week} completed. Team standing:", state.get("standing"))
                return state["grade"]
            player = state["player"]
            amount = player["bid"]  # Resume a request already accepted by the server.
            if amount is None:
                amount = 0 if player["remaining"] == 0 else algorithm.choose_bid(state)
            if type(amount) is not int or not 0 <= amount <= player["remaining"]:
                raise ValueError("choose_bid must return an integer from 0 to your remaining data.")
            receipt = request("POST", "/api/bid", json={"run_id": run_id, "round": state["round"], "bid": amount})
            while receipt["status"] == "waiting":
                # Your bid is accepted; wait until every teammate has submitted.
                time.sleep(poll_seconds)
                receipt = request("GET", "/api/result", params={"run_id": run_id, "round": state["round"]})
            feedback(receipt["result"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student-id", required=True, help="Your own student ID.")
    parser.add_argument("--base-url", default="http://www.toysugang.korea.ac.kr")
    parser.add_argument("--week", type=int, choices=[1, 2], default=1, help="Network to use (default: 1).")
    args = parser.parse_args()
    try:
        run(args.base_url, args.student_id, "1111", week=args.week)
    except KeyboardInterrupt:
        print("Client stopped. Missing requests for 60 seconds will stop your team's attempt.")
    except (RuntimeError, ValueError, requests.RequestException) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
