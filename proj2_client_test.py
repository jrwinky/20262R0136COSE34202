import math
import random
import requests
import time
import argparse

class Algorithm:
    def __init__(self):
        # ---------------------------------------------------------
        # 1. DETECTION & DRIFT TRACKERS (Anti-Overfitting)
        # ---------------------------------------------------------
        self.game_mode = "DETECT"
        self.detect_deliveries = []
        
        # Live EMA trackers to reverse-engineer the true server limits
        self.live_w1_mu = 100.0
        self.live_crest_mu = 184.0
        self.live_trough_mu = 16.0
        self.drift_threshold = 4.0 
        
        # ---------------------------------------------------------
        # 2. WEEK 1: GREEDY CONTINUOUS FRACTIONAL AIMD
        # ---------------------------------------------------------
        # Start immediately at 19% share to skip the ramp-up tax
        self.w1_fraction = 0.190 
        
        # ---------------------------------------------------------
        # 3. WEEK 2: GENERATIVE DP HMM 
        # ---------------------------------------------------------
        self.dp_crest_mu = 184.0
        self.dp_trough_mu = 16.0
        
        self.good_low, self.good_count = self._build_pmf(self.dp_crest_mu, 12.5, 141, 227)
        self.bad_low, self.bad_count = self._build_pmf(self.dp_trough_mu, 13.0, 0, 55, skew=2.0)
        self.hazard = [0.0, 0.0, 0.0, 50/190, 24/140, 30/116, 29/86, 26/57, 1.0]

        self.value_cache = {}          
        self.choice_cache = {}         
        
        self.min_bid = 1
        self.round_up_at = random.random() # Prevents harmonic collisions with identical teammates

        # DP State Variables
        self.big_target_loss = 0.25    
        self.big_rate = 30.0           
        self.big_ramp = True           
        self.big_ramp_step = 0.10
        self.big_avg = self.big_rate   
        self.big_avg_rate = 0.05
        self.big_step = 0.01           
        self.big_min = 5.0
        self.small_teams = [5, 8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 30, 33, 36, 40, 45, 50, 55, 60]
        self.big_levels = [0.85, 0.93, 1.0]   
        
        self.big_total = self._good_total_for_loss(self.big_target_loss)
        self.big_level = 1.0           
        self.stuck_n = 8               
        self.since_full = 0            
        self.good = [0.0] * 9
        self.bad = [0.0] * 9
        self.next_good = [0.0] * 9
        self.next_bad = [0.0] * 9
        self.last_big = False          
        self.big_full = False 
        
        self.capped = False
        self.team_guess = 0
        self.last_result_round = 0

    # ==========================================
    # GENERATIVE MATH ENGINE
    # ==========================================
    def _build_pmf(self, mu, sigma, min_w, max_w, skew=0.0):
        w_vals, p_vals = [], []
        for w in range(min_w, max_w + 1):
            z = (w - mu) / sigma
            pdf = math.exp(-0.5 * z**2)
            if skew != 0.0:
                pdf *= (1.0 + math.erf(skew * z / 1.41421356))
            p_vals.append(pdf)
        total = sum(p_vals)
        return min_w, [p / total for p in p_vals]

    def _rebuild_w2_tables(self):
        """Flushes DP Cache and regenerates PMFs if the server shifts"""
        self.good_low, self.good_count = self._build_pmf(self.dp_crest_mu, 12.5, int(self.dp_crest_mu - 40), int(self.dp_crest_mu + 40))
        self.bad_low, self.bad_count = self._build_pmf(self.dp_trough_mu, 13.0, 0, int(self.dp_trough_mu + 40), skew=2.0)
        self.big_total = self._good_total_for_loss(self.big_target_loss)
        self.value_cache.clear()
        self.choice_cache.clear()

    def to_int(self, target):
        bid = int(target)
        if target - bid > self.round_up_at:
            bid = bid + 1
        return max(self.min_bid, bid)

    # ==========================================
    # MAIN DISPATCHERS
    # ==========================================
    def choose_bid(self, observation: dict) -> int:
        rem = observation['player']['remaining']
        if rem <= 0: return 0
        
        # Both DETECT and W1 use the W1 logic to actively score points immediately
        if self.game_mode in ["DETECT", "W1"]:
            # Multiply our live fraction by the true learned server capacity
            expected_bid = self.live_w1_mu * self.w1_fraction
            base = int(expected_bid)
            prob = expected_bid - base
            bid = base + (1 if random.random() < prob else 0)
            bid = min(rem, max(1, bid))
            self.team_guess = bid / self.w1_fraction
            return bid
            
        elif self.game_mode == "W2":
            bid = self.choose_week2(rem)
            self.capped = (bid >= rem)
            self.team_guess = bid * self.load()
            return bid

    def on_result(self, result: dict) -> None:
        rnd = result['round']
        if rnd <= self.last_result_round: return
        self.last_result_round = rnd
        
        b, d, p = result['bid'], result['delivered'], result['penalty']
        if b <= 0:
            if self.game_mode == "W2":
                self.good = self.next_good
                self.bad = self.next_bad
            return

        ratio = d / b if b > 0 else 0
        w_guess = ratio * self.team_guess 

        # ---------------------------------------------------------
        # DETECTION PHASE (Rounds 1 - 15)
        # ---------------------------------------------------------
        if self.game_mode == "DETECT":
            self.detect_deliveries.append(d)
            self._update_w1_aimd(b, d, p)
            
            # W2 Warmup (Silent)
            self._update_w2_hmm(p > 0, ratio, w_guess)
            
            if rnd == 15:
                mean = sum(self.detect_deliveries) / len(self.detect_deliveries)
                var = sum((x - mean)**2 for x in self.detect_deliveries) / len(self.detect_deliveries)
                # Mathematical impossibility for W1 to breach 60 variance
                if var > 60.0:
                    self.game_mode = "W2"
                    # Reset HMM state cleanly to jump into square wave
                    self.good = [0.0] * 9; self.bad = [0.0] * 9
                    self.bad[2] = 1.0 
                else:
                    self.game_mode = "W1"
            return

# ---------------------------------------------------------
        # EXECUTION PHASE
        # ---------------------------------------------------------
        if self.game_mode == "W1":
            self._update_w1_aimd(b, d, p)
            if p > 0 and ratio < 0.30:
                self.game_mode = "W2"
                self.good = [0.0] * 9; self.bad = [0.0] * 9
                self.bad[2] = 1.0
                
        elif self.game_mode == "W2":
            if p > 0 and d > 0:
                est_w = d * self.load()
                dynamic_split = (self.live_crest_mu + self.live_trough_mu) / 2.0
                
                # Heavy drift tracker: Slow EMA 0.05 ignores single noisy rounds
                if est_w > dynamic_split:
                    self.live_crest_mu = 0.95 * self.live_crest_mu + 0.05 * est_w
                else:
                    self.live_trough_mu = 0.95 * self.live_trough_mu + 0.05 * est_w
                    
                # Massive threshold 15.0: Only flushes cache on major structural server shifts
                if abs(self.live_crest_mu - self.dp_crest_mu) > 15.0 or \
                   abs(self.live_trough_mu - self.dp_trough_mu) > 15.0:
                    self.dp_crest_mu = self.live_crest_mu
                    self.dp_trough_mu = self.live_trough_mu
                    self._rebuild_w2_tables()
                    
            self._update_w2_hmm(p > 0, ratio, w_guess)

    # ==========================================
    # WEEK 1: CONTINUOUS AIMD LOGIC
    # ==========================================
    def _update_w1_aimd(self, b, d, p):
        if p > 0 and d > 0:
            # Reverse-engineer W1 capacity to prevent overfitting to 100
            est_w = d / self.w1_fraction
            # Bound it safely
            est_w = max(50.0, min(150.0, est_w))
            self.live_w1_mu = 0.95 * self.live_w1_mu + 0.05 * est_w
            
            # Tiny penalty drop (0.4% network share) prevents plunging
            self.w1_fraction = max(0.01, self.w1_fraction - 0.004)
        else:
            # 3-Stage Rocket Push
            if self.w1_fraction < 0.192: inc = 0.010
            elif self.w1_fraction < 0.215: inc = 0.003
            else: inc = 0.001
            self.w1_fraction = min(1.0, self.w1_fraction + inc)

    # ==========================================
    # WEEK 2: GENERATIVE DP LOGIC
    # ==========================================
    def choose_week2(self, rem):
        self.next_good, self.next_bad = self.predict_from(self.good, self.bad)
        team = self.choose_team(self.next_good, self.next_bad)
        self.last_big = False
        self.big_full = False
        for f in self.big_levels:
            if team == int(self.big_ref() * f + 0.5):
                self.last_big = True
                self.big_full = f == self.big_levels[-1]
                self.big_level = f
                
                # RESTORED: Stable static rounding
                bid = self.to_int(self.big_rate * f)
                return min(rem, bid)
                
        # RESTORED: Stable static rounding
        bid = self.to_int(team / self.load())
        return min(rem, bid)

    def load(self):
        return max(1.0, self.big_total / self.big_avg)

    def people(self):
        return max(1, int(self.load() + 0.5))

    def _good_total_for_loss(self, loss):
        total = sum(self.good_count)
        below = 0
        for k in range(len(self.good_count)):
            below += self.good_count[k]
            if below / total >= loss:
                return self.good_low + k + 1
        return self.good_low + len(self.good_count)

    def _count_at_least(self, counts, low, x):
        total = 0
        for k in range(len(counts)):
            if low + k >= x: total += counts[k]
        return total / sum(counts)

    def _team_net(self, team, w, people):
        if team <= 0: return 0
        if team <= w: return team
        bids = []
        for i in range(people):
            b = team // people
            if i < team % people: b += 1
            bids.append(b)
        delivered = [min(b * w // team, b) for b in bids]
        lost = team - sum(delivered)
        penalty = [math.floor(1.5 * lost * b / team + 0.5) for b in bids]
        return sum(delivered) - sum(penalty)

    def _expected_net(self, counts, low, team, people):
        total = 0.0
        for k in range(len(counts)):
            if counts[k] > 0:
                total += counts[k] * self._team_net(team, low + k, people)
        return total / sum(counts)

    def team_values(self, team):
        people = self.people()
        key = (team, people)
        if key not in self.value_cache:
            self.value_cache[key] = (
                self._expected_net(self.good_count, self.good_low, team, people),
                self._expected_net(self.bad_count, self.bad_low, team, people),
                self._count_at_least(self.good_count, self.good_low, team),
                self._count_at_least(self.bad_count, self.bad_low, team))
        return self.value_cache[key]

    def big_ref(self): return self.big_rate * self.load()
    
    def candidates(self): return self.small_teams + [int(self.big_ref() * f + 0.5) for f in self.big_levels]

    def best_now(self, good, bad):
        p_good, p_bad = sum(good), sum(bad)
        best = None
        for team in self.candidates():
            v_good, v_bad, ok_good, ok_bad = self.team_values(team)
            v = p_good * v_good + p_bad * v_bad
            if best is None or v > best: best = v
        return best

    def choose_team(self, good, bad):
        key = tuple(round(x, 3) for x in good + bad) + (int(self.big_ref() + 0.5), self.people())
        if key in self.choice_cache: return self.choice_cache[key]
            
        p_good, p_bad = sum(good), sum(bad)
        best_team = 0
        best_score = None
        for team in self.candidates():
            v_good, v_bad, ok_good, ok_bad = self.team_values(team)
            score = p_good * v_good + p_bad * v_bad
            
            p = p_good * ok_good + p_bad * ok_bad
            if p > 1e-9:
                g2 = [x * ok_good / p for x in good]
                b2 = [x * ok_bad / p for x in bad]
                ng, nb = self.predict_from(g2, b2)
                score += p * self.best_now(ng, nb)
                
            p = p_good * (1 - ok_good)
            if p > 1e-9:
                ng, nb = self.predict_from([x / p_good for x in good], [0.0] * 9)
                score += p * self.best_now(ng, nb)
                
            p = p_bad * (1 - ok_bad)
            if p > 1e-9:
                ng, nb = self.predict_from([0.0] * 9, [x / p_bad for x in bad])
                score += p * self.best_now(ng, nb)
                
            if best_score is None or score > best_score:
                best_score = score
                best_team = team
                
        self.choice_cache[key] = best_team
        return best_team

    def predict_from(self, good, bad):
        next_good, next_bad = [0.0] * 9, [0.0] * 9
        for a in range(1, 9):
            h = self.hazard[a]
            next_good[1] += bad[a] * h
            next_bad[1] += good[a] * h
            if a < 8:
                next_good[a + 1] += good[a] * (1 - h)
                next_bad[a + 1] += bad[a] * (1 - h)
        return next_good, next_bad

    def _update_w2_hmm(self, lost, ratio, w_guess):
        B = self.team_guess
        was_big = self.last_big
        
        if not lost:
            if self.last_big: like_good = self._count_at_least(self.good_count, self.good_low, int(self.big_ref() * self.big_level + 0.5))
            else: like_good = self._count_at_least(self.good_count, self.good_low, B)
            like_bad = self._count_at_least(self.bad_count, self.bad_low, B)
        else:
            if ratio < 0.45: is_good = False                 
            elif self.last_big: is_good = True                  
            else: 
                dynamic_split = (self.live_crest_mu + self.live_trough_mu) / 2.0
                is_good = w_guess >= dynamic_split
                
            if is_good: like_good, like_bad = 1.0, 0.001
            else: like_good, like_bad = 0.001, 1.0
                
        total = 0.0
        for a in range(1, 9):
            self.next_good[a] *= like_good
            self.next_bad[a] *= like_bad
            total += self.next_good[a] + self.next_bad[a]
            
        if total > 0:
            for a in range(1, 9):
                self.good[a] = self.next_good[a] / total
                self.bad[a] = self.next_bad[a] / total
        else:
            self.good, self.bad = [0.0] * 9, [0.0] * 9
            if not lost: self.good[1] = 1.0
            else: self.bad[1] = 1.0

        good_round = was_big and sum(self.good) > 0.9 and not (lost and ratio < 0.45)
        if good_round and self.big_ramp:
            if lost:
                cut = min(0.97, max(0.85, ratio + 0.05))
                self.big_rate *= cut
                self.big_ramp = False
            elif not self.capped:
                self.big_rate *= (1 + self.big_ramp_step)
            self.big_avg = self.big_rate
        elif good_round:
            if self.big_full: self.since_full = 0
            else: self.since_full += 1
            stuck = self.since_full >= self.stuck_n
            if lost:
                down = self.big_step * (1 - self.big_target_loss) / self.big_target_loss
                self.big_rate *= (1 - down)
                if self.big_rate < self.big_min: self.big_rate = self.big_min
                self.since_full = 0
            elif not self.capped and (self.big_full or stuck):
                self.big_rate *= (1 + self.big_step)
                if stuck: self.since_full = 0
            self.big_avg += self.big_avg_rate * (self.big_rate - self.big_avg)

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