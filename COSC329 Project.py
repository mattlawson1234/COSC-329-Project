import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")
warnings.filterwarnings("ignore", message=".*google.generativeai.*")
import os
import io
import sys
import copy
import json
import contextlib
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import itertools
import datetime as dt

try:
    from pgmpy.models import DiscreteBayesianNetwork
except ImportError:
    from pgmpy.models import BayesianNetwork as DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def local_path(name):
    return os.path.join(BASE_DIR, name)

# Set as test date, remove or comment out to use today's date
PRETEND_TODAY = dt.date(2026, 12, 5)

# Select Test Student
# 0 = Advanced
# 1 = Struggling
# 2 = Low Stakes Same grades, but final worth only 10%
# 3 = Matthews
DEMO_INDEX = 2

CONCEPT_NODES = ["A", "B", "C"]
ACTIONS = ["Intense", "Light", "Rest"]
ACTION_HOURS = {"Intense": 5, "Light": 1, "Rest": 0}
ACTION_DESC = {"Intense": "mandatory 5h study block", "Light": "light 1h review",
               "Rest": "rest"}
HOURS_TO_MASTER = {"Easy": 4.0, "Hard": 12.0}

MAST_HIGH_GIVEN = {"Easy": 0.80, "Hard": 0.25}
STUDY_GAIN = {"Intense": 0.28, "Light": 0.06, "Rest": 0.0}
NEED_ADJ = {"Low": 0.15, "Med": 0.0, "High": -0.15}
STRESS_NEXT_HIGH = {
    ("Low", "Many"): {"Intense": 0.35, "Light": 0.10, "Rest": 0.05},
    ("Low", "Few"): {"Intense": 0.50, "Light": 0.30, "Rest": 0.45},
    ("High", "Many"): {"Intense": 0.85, "Light": 0.50, "Rest": 0.10},
    ("High", "Few"): {"Intense": 0.90, "Light": 0.70, "Rest": 0.50},
}

def p_pass(n_high, days, stress, action, need):
    gain = STUDY_GAIN[action] * (1 - 0.30 * n_high)
    if action == "Intense" and stress == "High":
        gain *= 0.6
    p = 0.10 + 0.25 * n_high + gain + NEED_ADJ[need]
    if action == "Rest" and days == "Few":
        p -= 0.10
    return min(0.98, max(0.02, p))

def build_network():
    model = DiscreteBayesianNetwork()
    edges = []
    for c in CONCEPT_NODES:
        edges += [(f"Diff_{c}", f"Mast_{c}"), (f"Mast_{c}", "ExamPass")]
    edges += [("Days", "ExamPass"), ("Stress", "ExamPass"), ("Action", "ExamPass"),
              ("Need", "ExamPass"),
              ("Stress", "StressNext"), ("Days", "StressNext"), ("Action", "StressNext")]
    model.add_edges_from(edges)

    cpds = []
    for c in CONCEPT_NODES:
        cpds.append(TabularCPD(f"Diff_{c}", 2, [[0.5], [0.5]],
                               state_names={f"Diff_{c}": ["Easy", "Hard"]}))
        cpds.append(TabularCPD(
            f"Mast_{c}", 2,
            [[1 - MAST_HIGH_GIVEN["Easy"], 1 - MAST_HIGH_GIVEN["Hard"]],
             [MAST_HIGH_GIVEN["Easy"], MAST_HIGH_GIVEN["Hard"]]],
            evidence=[f"Diff_{c}"], evidence_card=[2],
            state_names={f"Mast_{c}": ["Low", "High"], f"Diff_{c}": ["Easy", "Hard"]}))
    cpds.append(TabularCPD("Days", 2, [[0.5], [0.5]], state_names={"Days": ["Many", "Few"]}))
    cpds.append(TabularCPD("Stress", 2, [[0.6], [0.4]], state_names={"Stress": ["Low", "High"]}))
    cpds.append(TabularCPD("Need", 3, [[1 / 3], [1 / 3], [1 / 3]],
                           state_names={"Need": ["Low", "Med", "High"]}))
    cpds.append(TabularCPD("Action", 3, [[1 / 3]] * 3, state_names={"Action": ACTIONS}))

    ev = ["Mast_A", "Mast_B", "Mast_C", "Days", "Stress", "Action", "Need"]
    ev_states = ([["Low", "High"]] * 3 + [["Many", "Few"], ["Low", "High"], ACTIONS,
                                           ["Low", "Med", "High"]])
    cols = list(itertools.product(*ev_states))
    row = [p_pass(sum(m == "High" for m in c[:3]), c[3], c[4], c[5], c[6]) for c in cols]
    cpds.append(TabularCPD("ExamPass", 2, [row, [1 - p for p in row]], evidence=ev,
                           evidence_card=[len(s) for s in ev_states],
                           state_names={"ExamPass": ["Pass", "Fail"], **dict(zip(ev, ev_states))}))

    ev = ["Stress", "Days", "Action"]
    ev_states = [["Low", "High"], ["Many", "Few"], ACTIONS]
    cols = list(itertools.product(*ev_states))
    high = [STRESS_NEXT_HIGH[(s, d)][a] for s, d, a in cols]
    cpds.append(TabularCPD("StressNext", 2, [[1 - p for p in high], high], evidence=ev,
                           evidence_card=[2, 2, 3],
                           state_names={"StressNext": ["Low", "High"], **dict(zip(ev, ev_states))}))
    model.add_cpds(*cpds)
    assert model.check_model()
    return model

def grade_status(course):
    graded = [a for a in course["assignments"] if a.get("grade") is not None]
    ungraded = [a for a in course["assignments"] if a.get("grade") is None]
    earned = sum(a["weight"] * a["grade"] / 100 for a in graded)
    w_done = sum(a["weight"] for a in graded)
    avg = (earned / w_done * 100) if w_done else course["target_grade"]
    projected = earned + sum(a["weight"] * avg / 100 for a in ungraded)
    fw = course["final_weight"]
    raw_required = (course["target_grade"] - projected) / fw * 100
    gate = course.get("min_exam_score")
    required = max(raw_required, gate) if gate else raw_required
    return {"current_avg": avg, "earned": earned, "weight_done": w_done,
            "projected_pre_final": projected, "raw_required": raw_required,
            "required_final": required, "gate": gate}

def need_level(required):
    if required <= 60:
        return "Low"
    if required <= 85:
        return "Med"
    return "High"

def stakes(course):
    S = course["final_weight"] / 35.0
    if course.get("min_exam_score"):
        S *= 1.25
    return min(2.0, max(0.4, S))

def utility_table(S):
    return {("Pass", "Low"): 70 * S + 30, ("Pass", "High"): 70 * S,
            ("Fail", "Low"): 30, ("Fail", "High"): 0}

def mastery_from_grades(course):
    out = {}
    for cname in course["concepts"]:
        g = [a["grade"] for a in course["assignments"]
             if a.get("concept") == cname and a.get("grade") is not None]
        if not g:
            out[cname] = None
        else:
            m = sum(g) / len(g)
            out[cname] = "High" if m >= 75 else ("Low" if m < 65 else None)
    return out


def build_evidence(course, days_left, stress, hours, grade_mastery, need):
    ev = {"Days": "Many" if days_left > 7 else "Few", "Stress": stress, "Need": need}
    for node, (cname, diff) in zip(CONCEPT_NODES, course["concepts"].items()):
        ev[f"Diff_{node}"] = diff
        if hours[cname] >= HOURS_TO_MASTER[diff]:
            ev[f"Mast_{node}"] = "High"
        elif grade_mastery[cname] is not None:
            ev[f"Mast_{node}"] = grade_mastery[cname]
    return ev

_cache = {}

def expected_utilities(infer, evidence, S):
    key = (tuple(sorted(evidence.items())), round(S, 3))
    if key in _cache:
        return _cache[key]
    U = utility_table(S)
    res = {}
    for a in ACTIONS:
        joint = infer.query(["ExamPass", "StressNext"], evidence={**evidence, "Action": a},
                            joint=True, show_progress=False)
        res[a] = sum(joint.get_value(ExamPass=ep, StressNext=sn) * u for (ep, sn), u in U.items())
    _cache[key] = res
    return res

def p_stress_high(infer, evidence, action):
    f = infer.query(["StressNext"], evidence={**evidence, "Action": action}, show_progress=False)
    return f.get_value(StressNext="High")

class MockCalendar:
    def __init__(self, ics_path="study_plan.ics", verbose=False):
        self.events, self.ics_path, self.verbose = [], ics_path, verbose

    def clear(self, start_day, end_day):
        pass

    def add_event(self, title, start, end, description=""):
        self.events.append((title, start, end, description))
        if self.verbose:
            print(f"    [CAL] {start:%a %b %d %H:%M}-{end:%H:%M}  {title}")

    def save(self):
        fmt = "%Y%m%dT%H%M%S"
        L = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//BayesStudyPlanner//EN"]
        for i, (t, s, e, d) in enumerate(self.events):
            L += ["BEGIN:VEVENT", f"UID:study-{i}@bayesplanner", f"DTSTAMP:{s:{fmt}}",
                  f"DTSTART:{s:{fmt}}", f"DTEND:{e:{fmt}}", f"SUMMARY:{t}",
                  f"DESCRIPTION:{d}", "END:VEVENT"]
        L.append("END:VCALENDAR")
        path = local_path(self.ics_path)
        try:
            f = open(path, "w")
        except OSError:
            path = os.path.join(os.path.expanduser("~"), self.ics_path)
            f = open(path, "w")
        with f:
            f.write("\n".join(L))
        print(f"  -> {len(self.events)} calendar events saved to {path}")

def open_in_chrome(url):
    import webbrowser
    if sys.platform == "darwin":
        import subprocess
        if subprocess.call(["open", "-a", "Google Chrome", url]) == 0:
            return
    webbrowser.open(url)

class GoogleCalendar:
    SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
    TZ = "America/Vancouver"
    TAG = "bayes-study-planner"

    def __init__(self, calendar_id="primary"):
        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build
        except ImportError as e:
            py = f'"{sys.executable}"' if " " in sys.executable else sys.executable
            sys.exit(f"Couldn't import the Google libraries ({e}).\n"
                     f"This script is running with: {sys.executable}\n"
                     f"Install them into that same Python, then press the button again:\n"
                     f"  {py} -m pip install google-api-python-client google-auth-oauthlib")
        import glob
        token_file = local_path("token.json")
        found = [local_path("credentials.json")] + sorted(glob.glob(local_path("client_secret*.json")))
        found = [f for f in found if os.path.exists(f)]
        cred_file = found[0] if found else local_path("credentials.json")
        if not found and not os.path.exists(token_file):
            sys.exit(f"Google credentials file not found. Put it in this folder:\n  {BASE_DIR}\n"
                     "and name it credentials.json (a client_secret_....json file also works).\n"
                     "To get it: Google Cloud Console > APIs & Services > Credentials > "
                     "Create credentials > OAuth client ID > Desktop app > Download JSON.\n"
                     "Full steps are in the GoogleCalendar docstring in this script.")
        creds = None
        if os.path.exists(token_file):
            creds = Credentials.from_authorized_user_file(token_file, self.SCOPES)
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if sys.platform == "darwin":
                    import webbrowser
                    webbrowser.register("chrome-mac", None, webbrowser.GenericBrowser(
                        ["open", "-a", "Google Chrome", "%s"]))
                    kwargs = {"browser": "chrome-mac"}
                else:
                    kwargs = {}
                creds = InstalledAppFlow.from_client_secrets_file(
                    cred_file, self.SCOPES).run_local_server(port=0, **kwargs)
            with open(token_file, "w") as f:
                f.write(creds.to_json())
        self.service = build("calendar", "v3", credentials=creds)
        self.calendar_id = calendar_id
        self.count = 0
        self.first_day = None

    def clear(self, start_day, end_day):
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(self.TZ)
        tmin = dt.datetime.combine(start_day, dt.time(0), tzinfo=tz).isoformat()
        tmax = dt.datetime.combine(end_day, dt.time(23, 59), tzinfo=tz).isoformat()
        token, removed = None, 0
        while True:
            res = self.service.events().list(
                calendarId=self.calendar_id, timeMin=tmin, timeMax=tmax, singleEvents=True,
                privateExtendedProperty=f"source={self.TAG}", pageToken=token).execute()
            for ev in res.get("items", []):
                self.service.events().delete(calendarId=self.calendar_id,
                                             eventId=ev["id"]).execute()
                removed += 1
            token = res.get("nextPageToken")
            if not token:
                break
        if removed:
            print(f"  removed {removed} earlier planner events from Google Calendar")

    def add_event(self, title, start, end, description=""):
        body = {"summary": title, "description": description,
                "start": {"dateTime": start.isoformat(), "timeZone": self.TZ},
                "end": {"dateTime": end.isoformat(), "timeZone": self.TZ},
                "extendedProperties": {"private": {"source": self.TAG}}}
        ev = self.service.events().insert(calendarId=self.calendar_id, body=body).execute()
        self.count += 1
        if self.first_day is None or start.date() < self.first_day:
            self.first_day = start.date()
        print(f"    [GCAL] {start:%a %b %d %H:%M}  {title}  ->  {ev.get('htmlLink')}")

    def save(self):
        print(f"  -> {self.count} events written to your Google Calendar ({self.calendar_id})")
        if self.first_day and "--no-open" not in sys.argv:
            d = self.first_day
            url = f"https://calendar.google.com/calendar/u/0/r/week/{d.year}/{d.month}/{d.day}"
            print(f"  opening Chrome at {url}")
            open_in_chrome(url)


DAY_START, DAY_END = dt.time(9, 0), dt.time(21, 0)
EXAM_HOURS = 3
BUFFER = dt.timedelta(minutes=30)


def _free_gaps(day, busy):
    lo, hi = dt.datetime.combine(day, DAY_START), dt.datetime.combine(day, DAY_END)
    blocked = sorted((s - BUFFER, e + BUFFER) for s, e in busy)
    gaps, cur = [], lo
    for s, e in blocked:
        if e <= cur or s >= hi:
            continue
        if s > cur:
            gaps.append((cur, s))
        cur = max(cur, e)
    if cur < hi:
        gaps.append((cur, hi))
    return gaps


def _find_slot(day, busy, hours):
    need = dt.timedelta(hours=hours)
    for s, e in _free_gaps(day, busy):
        if e - s >= need:
            return s, s + need
    return None


def schedule_day(cal, day, plan, exam_busy=()):
    busy = list(exam_busy)
    study = sorted([(c, a) for c, a in plan if a != "Rest"], key=lambda x: x[1] != "Intense")
    for cname, action in study:
        remaining, part = ACTION_HOURS[action], 0
        while remaining > 0:
            slot = None
            for h in range(int(remaining), 0, -1):
                slot = _find_slot(day, busy, h)
                if slot:
                    break
            if not slot:
                print(f"    [warning] {day:%b %d}: no free time left for {remaining}h of {cname}")
                break
            hrs = (slot[1] - slot[0]).seconds // 3600
            part += 1
            if action == "Intense":
                title = f"[MANDATORY] {cname}: intense study ({hrs}h)"
            else:
                title = f"{cname}: light review (1h)"
            if action == "Intense" and (hrs < remaining or part > 1):
                title += f" - part {part}"
            cal.add_event(title, slot[0], slot[1],
                          "Scheduled by Bayesian planner (grades, exam weight, stress).")
            busy.append(slot)
            remaining -= hrs
    if not study:
        gaps = [g for g in _free_gaps(day, busy) if g[1] - g[0] >= dt.timedelta(hours=1)]
        if gaps:
            s0, e0 = gaps[0]
            cal.add_event("REST DAY - nothing scheduled", s0, min(e0, s0 + dt.timedelta(hours=8)),
                          "Calendar cleared by Bayesian planner to protect against burnout.")

def default_concepts(names, grade):
    n_hard = 0 if grade >= 90 else 1 if grade >= 80 else 2 if grade >= 70 else 3
    return {n: ("Hard" if i < n_hard else "Easy") for i, n in enumerate(names)}

def parse_profile(p):
    for c in p["courses"]:
        if isinstance(c["exam"], str):
            c["exam_dt"] = dt.datetime.fromisoformat(c["exam"])
        if "current_grade" in c and not c.get("assignments"):
            c["assignments"] = [{"name": "Coursework so far",
                                 "weight": 100 - c["final_weight"], "grade": c["current_grade"]}]
        if "concepts" not in c or isinstance(c["concepts"], list):
            c["concepts"] = default_concepts(c.get("concepts", ["Topic 1", "Topic 2", "Topic 3"]),
                                             c.get("current_grade", 75))
        c.setdefault("target_grade", c.get("current_grade", 70))
        if len(c["concepts"]) != 3:
            raise ValueError(f"{c['name']}: exactly 3 concepts required")
        tot = sum(a["weight"] for a in c["assignments"]) + c["final_weight"]
        if abs(tot - 100) > 0.01:
            print(f"  [warning] {c['name']}: weights sum to {tot}, not 100")
    return p

def print_status(profile):
    print(f"\n########  {profile['student']}  ########")
    print("Course status (from grades and weights):")
    for c in profile["courses"]:
        g = grade_status(c)
        need = need_level(g["required_final"])
        note = ""
        if g["required_final"] > 100:
            note = "  (target out of reach - planner treats as High need)"
        elif g["required_final"] <= 0:
            note = "  (target already secured)"
        if g["gate"]:
            note += f"  (must score >= {g['gate']}% on the exam to pass the course; raw target need {g['raw_required']:.0f}%)"
        print(f"  {c['name']:10s} exam {c['exam_dt']:%a %b %d %H:%M}  avg so far {g['current_avg']:.0f}%  "
              f"final worth {c['final_weight']}%  target {c['target_grade']}%  "
              f"=> need {g['required_final']:.0f}% on final [{need}]  stakes x{stakes(c):.2f}{note}")

def plan_until_exams(infer, profile, cal, start, record=None):
    courses = profile["courses"]
    cap = profile.get("max_study_hours_per_day", 6)
    stress = profile.get("stress", "Low")
    info = {}
    for c in courses:
        g = grade_status(c)
        info[c["name"]] = {"need": need_level(g["required_final"]), "S": stakes(c),
                           "gm": mastery_from_grades(c),
                           "hours": {k: 0.0 for k in c["concepts"]}}
    if hasattr(cal, "clear"):
        cal.clear(start, max(c["exam_dt"].date() for c in courses))
    exam_busy = []
    for c in courses:
        end = c["exam_dt"] + dt.timedelta(hours=c.get("exam_hours", EXAM_HOURS))
        exam_busy.append((c["exam_dt"], end))
        cal.add_event(f"EXAM: {c['name']} final", c["exam_dt"], end)

    last = max(c["exam_dt"].date() for c in courses)
    day = start
    print(f"\nDaily plan (stress carried forward; cap {cap}h/day):")
    while day < last:
        active = [c for c in courses if c["exam_dt"].date() > day]
        if not active:
            break
        eus, evs = {}, {}
        for c in active:
            i = info[c["name"]]
            days_left = (c["exam_dt"].date() - day).days
            ev = build_evidence(c, days_left, stress, i["hours"], i["gm"], i["need"])
            evs[c["name"]] = ev
            eus[c["name"]] = expected_utilities(infer, ev, i["S"])
        best_combo, best_val = None, None
        for combo in itertools.product(ACTIONS, repeat=len(active)):
            if sum(ACTION_HOURS[a] for a in combo) > cap:
                continue
            val = sum(eus[c["name"]][a] for c, a in zip(active, combo))
            if best_val is None or val > best_val:
                best_combo, best_val = combo, val
        plan = [(c["name"], a) for c, a in zip(active, best_combo)]
        schedule_day(cal, day, plan, exam_busy)
        if record is not None:
            record.append({"date": day.isoformat(), "stress": stress,
                           "plan": [[n, a] for n, a in plan]})

        desc = ", ".join(f"{n}:{a}" for n, a in plan)
        print(f"  {day:%a %b %d}  stress={stress:4s}  {desc}")

        for c, a in zip(active, best_combo):
            i = info[c["name"]]
            todo = [k for k, d in c["concepts"].items() if i["hours"][k] < HOURS_TO_MASTER[d]]
            for k in todo:
                i["hours"][k] += ACTION_HOURS[a] / len(todo)
        lead_idx = max(range(len(active)), key=lambda j: ACTION_HOURS[best_combo[j]])
        lead = active[lead_idx]
        ph = p_stress_high(infer, evs[lead["name"]], best_combo[lead_idx])
        stress = "High" if ph > 0.5 else "Low"
        day += dt.timedelta(days=1)

def day_one_decisions(infer, profile, start):
    stress = profile.get("stress", "Low")
    print("\nDay-1 expected utilities per course:")
    for c in profile["courses"]:
        g = grade_status(c)
        i_need, S, gm = need_level(g["required_final"]), stakes(c), mastery_from_grades(c)
        hours = {k: 0.0 for k in c["concepts"]}
        dl = (c["exam_dt"].date() - start).days
        ev = build_evidence(c, dl, stress, hours, gm, i_need)
        eus = expected_utilities(infer, ev, S)
        best = max(eus, key=eus.get)
        print(f"  {c['name']:10s} " + "  ".join(f"EU({a})={eus[a]:6.1f}" for a in ACTIONS)
              + f"   -> {best} ({ACTION_DESC[best]})")

def run_profile(infer, profile, cal, start):
    profile = parse_profile(profile)
    if profile.get("as_of"):
        start = dt.date.fromisoformat(profile["as_of"]) + dt.timedelta(days=1)
    past = [c for c in profile["courses"] if c["exam_dt"].date() < start]
    if past:
        print(f"\n  [note] exam(s) already over as of {start:%b %d}, skipped: "
              + ", ".join(c["name"] for c in past))
        profile["courses"] = [c for c in profile["courses"] if c not in past]
        if not profile["courses"]:
            print("  nothing left to plan.")
            return
    print_status(profile)
    day_one_decisions(infer, profile, start)
    plan_until_exams(infer, profile, cal, start)
    cal.save()

def demo_profiles(today):
    advanced = {
        "student": "Advanced student", "stress": "Low", "max_study_hours_per_day": 6,
        "courses": [
            {"name": "MANF 455", "exam": "2026-12-12 08:30", "final_weight": 40,
             "current_grade": 90, "target_grade": 90,
             "concepts": ["Personnel requirements", "Parking lot layout", "Facility layout"]},
            {"name": "ENGR 303", "exam": "2026-12-12 19:00", "final_weight": 40,
             "current_grade": 91, "target_grade": 91, "min_exam_score": 45,
             "concepts": ["Scheduling (AON/CPM)", "Monte Carlo", "Costing"]},
            {"name": "ENGR 492", "exam": "2026-12-16 15:30", "final_weight": 20,
             "current_grade": 94, "target_grade": 94,
             "concepts": ["Beam elements", "Frame assembly", "Load cases"]},
            {"name": "COSC 329", "exam": "2026-12-17 09:00", "final_weight": 35,
             "current_grade": 92, "target_grade": 92, "min_exam_score": 50,
             "concepts": ["Bayes nets", "DBNs", "Clustering"]},
        ]}
    struggling = {
        "student": "Struggling student", "stress": "Low", "max_study_hours_per_day": 6,
        "courses": [
            {"name": "MANF 455", "exam": "2026-12-12 08:30", "final_weight": 40,
             "current_grade": 56, "target_grade": 70,
             "concepts": ["Personnel requirements", "Parking lot layout", "Facility layout"]},
            {"name": "ENGR 303", "exam": "2026-12-12 19:00", "final_weight": 40,
             "current_grade": 54, "target_grade": 70, "min_exam_score": 45,
             "concepts": ["Scheduling (AON/CPM)", "Monte Carlo", "Costing"]},
            {"name": "ENGR 492", "exam": "2026-12-16 15:30", "final_weight": 20,
             "current_grade": 58, "target_grade": 70,
             "concepts": ["Beam elements", "Frame assembly", "Load cases"]},
            {"name": "COSC 329", "exam": "2026-12-17 09:00", "final_weight": 35,
             "current_grade": 55, "target_grade": 70, "min_exam_score": 50,
             "concepts": ["Bayes nets", "DBNs", "Clustering"]},
        ]}
    low_stakes = {
        "student": "Same grades, but final worth only 10%", "stress": "Low",
        "max_study_hours_per_day": 6,
        "courses": [
            {"name": "MANF 455", "exam": "2026-12-12 08:30", "final_weight": 10,
             "current_grade": 56, "target_grade": 70,
             "concepts": ["Personnel requirements", "Parking lot layout", "Facility layout"]},
            {"name": "ENGR 303", "exam": "2026-12-12 19:00", "final_weight": 10,
             "current_grade": 54, "target_grade": 70, "min_exam_score": 45,
             "concepts": ["Scheduling (AON/CPM)", "Monte Carlo", "Costing"]},
            {"name": "ENGR 492", "exam": "2026-12-16 15:30", "final_weight": 10,
             "current_grade": 58, "target_grade": 70,
             "concepts": ["Beam elements", "Frame assembly", "Load cases"]},
            {"name": "COSC 329", "exam": "2026-12-17 09:00", "final_weight": 10,
             "current_grade": 55, "target_grade": 70, "min_exam_score": 50,
             "concepts": ["Bayes nets", "DBNs", "Clustering"]},
        ]}
#My classes and case
    matthew = {
        "student": "Matthew's finals", "stress": "Low",
        "max_study_hours_per_day": 6,
        "courses": [
            {"name": "MANF 455", "exam": "2026-12-12 08:30", "final_weight": 40,
             "current_grade": 73, "target_grade": 73,
             "concepts": ["Personnel requirements", "Parking lot layout", "Facility layout"]},
            {"name": "ENGR 303", "exam": "2026-12-12 19:00", "final_weight": 40,
             "current_grade": 84, "target_grade": 84, "min_exam_score": 45,
             "concepts": ["Scheduling (AON/CPM)", "Monte Carlo", "Costing"]},
            {"name": "ENGR 492", "exam": "2026-12-16 15:30", "final_weight": 20,
             "current_grade": 93, "target_grade": 93,
             "concepts": ["Beam elements", "Frame assembly", "Load cases"]},
            {"name": "COSC 329", "exam": "2026-12-17 09:00", "final_weight": 35,
             "current_grade": 81, "target_grade": 81, "min_exam_score": 50,
             "concepts": ["Bayes nets", "DBNs", "Clustering"]},
        ]}
    return [advanced, struggling, low_stakes, matthew]

def _num(v, label, lo=None, hi=None, required=False):
    if v is None or str(v).strip() == "":
        if required:
            raise ValueError(f"{label} is required")
        return None
    try:
        x = float(v)
    except ValueError:
        raise ValueError(f"{label} must be a number")
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise ValueError(f"{label} must be between {lo} and {hi}")
    return x


def sanitize_profile(raw):
    stress = raw.get("stress") if raw.get("stress") in ("Low", "High") else "Low"
    cap = _num(raw.get("max_study_hours_per_day"), "Max study hours per day", 1, 16) or 6
    prof = {"student": "Web user", "stress": stress, "max_study_hours_per_day": int(cap),
            "courses": []}
    warnings = []
    for i, c in enumerate(raw.get("courses", []), 1):
        name = (c.get("name") or "").strip() or f"Course {i}"
        try:
            exam = dt.datetime.fromisoformat(str(c.get("exam", "")))
        except ValueError:
            raise ValueError(f"{name}: enter the exam date and time")
        fw = _num(c.get("final_weight"), f"{name}: final exam weight", 0.1, 100, required=True)
        cur = _num(c.get("current_grade"), f"{name}: current grade", 0, 100)
        target = _num(c.get("target_grade"), f"{name}: target grade", 0, 100)
        gate = _num(c.get("min_exam_score"), f"{name}: minimum exam score", 0, 100)
        hours = _num(c.get("exam_hours"), f"{name}: exam length", 0.5, 8)

        concept_rows = c.get("concepts") or []
        names = []
        concepts = {}
        for j in range(3):
            row = concept_rows[j] if j < len(concept_rows) else {}
            cname = (row.get("name") or "").strip() or f"Topic {j + 1}"
            while cname in concepts:
                cname += f" ({j + 1})"
            concepts[cname] = "Hard" if row.get("difficulty") == "Hard" else "Easy"
            names.append(cname)

        assignments = []
        for a in c.get("assignments") or []:
            w = _num(a.get("weight"), f"{name}: assignment weight", 0, 100)
            g = _num(a.get("grade"), f"{name}: assignment grade", 0, 100)
            if w is None and g is None and not (a.get("name") or "").strip():
                continue                      # empty row
            if w is None:
                raise ValueError(f"{name}: every assignment needs a weight")
            item = {"name": (a.get("name") or "Assignment").strip(), "weight": w, "grade": g}
            tag = a.get("concept")
            if tag in (0, 1, 2, "0", "1", "2"):
                item["concept"] = names[int(tag)]
            assignments.append(item)

        graded = [a for a in assignments if a["grade"] is not None]
        if assignments:
            tot = sum(a["weight"] for a in assignments) + fw
            if abs(tot - 100) > 0.01:
                warnings.append(f"{name}: assignment weights + final = {tot:g}%, not 100%.")
        if not graded and cur is None:
            raise ValueError(f"{name}: enter your current grade (or add graded assignments)")
        if target is None:
            if cur is not None:
                target = cur
            else:
                wd = sum(a["weight"] for a in graded)
                target = sum(a["weight"] * a["grade"] for a in graded) / wd if wd else 70
        course = {"name": name, "exam": exam.isoformat(), "final_weight": fw,
                  "target_grade": target, "concepts": concepts, "assignments": assignments}
        if cur is not None:
            course["current_grade"] = cur
        if gate is not None:
            course["min_exam_score"] = gate
        if hours is not None:
            course["exam_hours"] = hours
        prof["courses"].append(course)
    if not prof["courses"]:
        raise ValueError("Add at least one course")
    prof["_warnings"] = warnings
    return prof


def prepare_profile(profile, start):
    with contextlib.redirect_stdout(io.StringIO()):
        profile = parse_profile(copy.deepcopy(profile))
    skipped = [c["name"] for c in profile["courses"] if c["exam_dt"].date() < start]
    profile["courses"] = [c for c in profile["courses"] if c["exam_dt"].date() >= start]
    return profile, skipped

def _kind(title):
    if title.startswith("EXAM"):
        return "exam"
    if title.startswith("REST"):
        return "rest"
    return "intense" if "MANDATORY" in title else "light"

def compute_plan(infer, raw, start):
    profile, skipped = prepare_profile(sanitize_profile(raw), start)
    if not profile["courses"]:
        raise ValueError("Every exam is before the plan's start date - nothing left to plan.")
    stress = profile["stress"]
    cal, record = MockCalendar(), []
    with contextlib.redirect_stdout(io.StringIO()):
        plan_until_exams(infer, profile, cal, start, record=record)

    by_day = {r["date"]: r for r in record}
    hours_planned = {c["name"]: 0 for c in profile["courses"]}
    for r in record:
        for n, a in r["plan"]:
            hours_planned[n] += ACTION_HOURS[a]

    courses, dayone = [], []
    for c in profile["courses"]:
        g = grade_status(c)
        need = need_level(g["required_final"])
        courses.append({
            "name": c["name"], "exam": c["exam_dt"].isoformat(), "avg": round(g["current_avg"], 1),
            "final_weight": c["final_weight"], "target": round(c["target_grade"], 1),
            "required": round(g["required_final"], 1), "raw_required": round(g["raw_required"], 1),
            "need": need, "stakes": round(stakes(c), 2), "gate": g["gate"],
            "hours": hours_planned[c["name"]]})
        gm = mastery_from_grades(c)
        ev = build_evidence(c, (c["exam_dt"].date() - start).days, stress,
                            {k: 0.0 for k in c["concepts"]}, gm, need)
        eus = expected_utilities(infer, ev, stakes(c))
        best = max(eus, key=eus.get)
        dayone.append({"name": c["name"], "eu": {a: round(eus[a], 1) for a in ACTIONS},
                       "best": best})

    last = max(c["exam_dt"].date() for c in profile["courses"])
    days, grid = [], []
    d = start
    while d <= last:
        r = by_day.get(d.isoformat())
        days.append({"date": d.isoformat(), "stress": r["stress"] if r else "",
                     "hours": sum(ACTION_HOURS[a] for _, a in r["plan"]) if r else 0})
        d += dt.timedelta(days=1)
    for c in profile["courses"]:
        cells = []
        for day in days:
            dd = dt.date.fromisoformat(day["date"])
            ed = c["exam_dt"].date()
            if dd == ed:
                cells.append({"t": "exam", "label": f"{c['exam_dt']:%H:%M}"})
            elif dd > ed:
                cells.append({"t": "done"})
            else:
                act = dict(by_day.get(day["date"], {}).get("plan", [])).get(c["name"])
                cells.append({"t": act.lower(), "h": ACTION_HOURS[act]} if act else {"t": "done"})
        grid.append({"course": c["name"], "cells": cells})

    events = [{"title": t, "start": s.isoformat(), "end": e.isoformat(), "kind": _kind(t)}
              for t, s, e, _ in sorted(cal.events, key=lambda x: x[1])]
    return {"start": start.isoformat(), "skipped": skipped, "warnings": profile.get("_warnings", []),
            "courses": courses, "dayone": dayone, "days": days, "grid": grid, "events": events}

def write_to_google(infer, raw, start):
    profile, _ = prepare_profile(sanitize_profile(raw), start)
    if not profile["courses"]:
        raise ValueError("Every exam is before the plan's start date - nothing left to plan.")
    try:
        cal = GoogleCalendar()
        plan_until_exams(infer, profile, cal, start)
        cal.save()
    except SystemExit as e:
        raise ValueError(str(e.code))
    return {"ok": True, "count": cal.count}


def web_defaults(today):
    demo = demo_profiles(today)[DEMO_INDEX]
    out = []
    for c in demo["courses"]:
        graded = [a for a in c.get("assignments", []) if a.get("grade") is not None]
        w_done = sum(a["weight"] for a in graded)
        cur = c.get("current_grade")
        if cur is None and w_done:
            cur = round(sum(a["weight"] * a["grade"] / 100 for a in graded) / w_done * 100, 1)

        raw_concepts = c.get("concepts", ["Topic 1", "Topic 2", "Topic 3"])
        if isinstance(raw_concepts, dict):
            concept_list = [{"name": k, "difficulty": v} for k, v in raw_concepts.items()]
        else:
            cons = default_concepts(raw_concepts, cur if cur is not None else 75)
            concept_list = [{"name": n, "difficulty": d} for n, d in cons.items()]

        concept_names = [item["name"] for item in concept_list]
        assignments = []
        for a in c.get("assignments", []):
            tag = ""
            if a.get("concept") in concept_names:
                tag = str(concept_names.index(a["concept"]))
            assignments.append({
                "name": a.get("name", ""),
                "weight": a.get("weight", ""),
                "grade": "" if a.get("grade") is None else a.get("grade"),
                "concept": tag,
            })

        out.append({"name": c["name"], "exam": c["exam"].replace(" ", "T"),
                    "final_weight": c["final_weight"],
                    "current_grade": "" if cur is None else cur,
                    "target_grade": c.get("target_grade", ""),
                    "min_exam_score": c.get("min_exam_score", ""), "exam_hours": "",
                    "concepts": concept_list,
                    "assignments": assignments})
    return {"student": demo.get("student", ""),
            "start": today.isoformat(), "stress": demo.get("stress", "Low"),
            "max_study_hours_per_day": demo.get("max_study_hours_per_day", 6), "courses": out}

def serve_web(today, port=8765):
    infer = VariableElimination(build_network())

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self._send(200, WEB_PAGE, "text/html")
            elif self.path == "/defaults":
                self._send(200, json.dumps(web_defaults(today)))
            else:
                self._send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                start = dt.date.fromisoformat(body.get("start") or today.isoformat())
                if self.path == "/plan":
                    result = compute_plan(infer, body, start)
                elif self.path == "/google":
                    result = write_to_google(infer, body, start)
                else:
                    return self._send(404, json.dumps({"error": "not found"}))
                self._send(200, json.dumps(result))
            except ValueError as e:
                self._send(400, json.dumps({"error": str(e)}))
            except Exception as e:                 # keep the server alive, show the message
                self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))

    try:
        server = HTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        server = HTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Study planner is running at {url}   (press Ctrl+C to stop)")
    print(f"Python in use: {sys.executable}")
    if "--no-open" not in sys.argv:
        threading.Timer(0.8, open_in_chrome, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


WEB_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Finals planner</title>
<style>
:root{
  --ground:#EDF0F3; --ink:#17212B; --muted:#5B6773; --rule:#C5CDD6; --field:#FFFFFF;
  --blue:#1F4E8C; --intense:#A63D2F; --light:#2B7F7A; --rest:#9AA5B1; --bad:#A63D2F;
}
*{box-sizing:border-box}
body{margin:0;background:var(--ground);color:var(--ink);
  font:15px/1.45 "Avenir Next","Segoe UI",system-ui,sans-serif}
h1,h2,h3{font-family:Charter,"Iowan Old Style",Georgia,serif;font-weight:600;margin:0;letter-spacing:.005em}
header{padding:28px 32px 20px;border-bottom:2px solid var(--ink)}
header h1{font-size:34px;line-height:1.1}
header p{margin:6px 0 0;color:var(--muted);max-width:62ch}
.layout{display:grid;grid-template-columns:minmax(330px,440px) minmax(0,1fr);gap:0;align-items:start}
@media (max-width:980px){.layout{grid-template-columns:1fr}}
.inputs{padding:22px 28px 32px;border-right:1px solid var(--rule)}
.results{padding:22px 32px 48px}
h2{font-size:22px;margin-bottom:10px}
h3{font-size:17px}
.settings{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-bottom:6px}
label.f{display:block;font-size:13px;color:var(--muted)}
label.f input,label.f select{margin-top:3px}
input,select{width:100%;font:inherit;color:var(--ink);background:var(--field);
  border:1px solid #A9B3BE;border-radius:3px;padding:6px 8px;min-height:34px}
input:focus-visible,select:focus-visible,button:focus-visible,summary:focus-visible{
  outline:3px solid var(--blue);outline-offset:1px}
.course{border-top:2px solid var(--ink);padding:14px 0 12px;margin-top:14px}
.course-head{display:flex;gap:10px;align-items:end;margin-bottom:10px}
.course-head .grow{flex:1}
.fields{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:8px}
@media (max-width:560px){.fields{grid-template-columns:repeat(2,1fr)}}
details{margin-top:8px}
summary{cursor:pointer;color:var(--blue);font-weight:600;padding:4px 0}
.row{display:grid;gap:6px;margin:6px 0}
.concept{grid-template-columns:1fr 90px}
.assign{grid-template-columns:1.4fr 70px 70px 90px 28px}
.mini{font-size:12px;color:var(--muted);margin:8px 0 0}
button{font:inherit;cursor:pointer;border-radius:3px;border:1px solid var(--ink);
  background:transparent;color:var(--ink);padding:7px 12px;min-height:34px}
button:hover{background:#DFE5EB}
button.primary{background:var(--blue);border-color:var(--blue);color:#fff;font-weight:600}
button.primary:hover{background:#184073}
button.x{border:none;padding:0 6px;color:var(--muted);min-height:30px}
.actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:18px}
#err{color:var(--bad);margin-top:10px;min-height:1.4em;font-weight:600}
#note{color:var(--muted);margin:2px 0 12px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--muted);margin:10px 0 4px}
.sw{display:inline-block;width:14px;height:14px;vertical-align:-2px;margin-right:5px;border-radius:2px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%}
.grid th,.grid td{padding:0;text-align:center}
.grid thead th{font-weight:600;font-size:12px;padding:4px 2px 8px;color:var(--muted);min-width:56px}
.grid thead th b{display:block;color:var(--ink);font-size:15px}
.grid tbody th{text-align:left;font-weight:600;padding:0 14px 0 0;white-space:nowrap;font-size:14px}
.grid tbody th small{display:block;font-weight:400;color:var(--muted);font-size:12px}
.grid td{height:46px;border:3px solid var(--ground)}
.c-intense{background:var(--intense);color:#fff;font-weight:700}
.c-light{background:var(--light);color:#fff;font-weight:600}
.c-rest{background:repeating-linear-gradient(135deg,#D5DBE1 0 5px,#E6EAEE 5px 10px);color:var(--muted);font-size:12px}
.c-exam{background:var(--ink);color:#fff;font-size:12px;font-weight:600}
.c-done{background:transparent}
.grid tfoot td,.grid tfoot th{font-size:12px;color:var(--muted);padding-top:6px;height:auto;border:none}
.grid tfoot th{text-align:left;padding-right:14px;font-weight:600}
.hi{color:var(--bad);font-weight:700}
section.block{margin-top:34px}
.why th,.why td{padding:7px 10px 7px 0;text-align:left;border-bottom:1px solid var(--rule);font-size:14px;white-space:nowrap}
.why th{font-size:12px;color:var(--muted);font-weight:600}
.why td.best{font-weight:700}
.why .note{white-space:normal;color:var(--muted);font-size:13px;border-bottom:none;padding-top:0}
.day{margin:0 0 14px}
.day h3{font-size:15px;margin-bottom:4px}
.ev{display:grid;grid-template-columns:104px 1fr auto;gap:10px;padding:3px 0 3px 10px;border-left:5px solid var(--rest);font-size:14px}
.ev.intense{border-color:var(--intense)} .ev.light{border-color:var(--light)}
.ev.exam{border-color:var(--ink);font-weight:700} .ev.rest{border-color:var(--rest);color:var(--muted)}
.ev time{font-variant-numeric:tabular-nums;color:var(--muted)}
a.add{color:var(--blue);font-size:13px;text-decoration:none;padding:0 6px}
a.add:hover{text-decoration:underline}
.adv{margin-top:10px}
#gstatus{color:var(--muted);align-self:center;white-space:pre-wrap}
@media (prefers-reduced-motion:no-preference){.results.fresh .grid{animation:rise .35s ease-out}}
@keyframes rise{from{opacity:.4;transform:translateY(4px)}to{opacity:1;transform:none}}
</style>
</head>
<body>
<header>
  <h1>Finals planner</h1>
  <p>Enter your exams and marks. A Bayesian network estimates your chance of hitting your target
     and your stress, and picks each day's study load for every course.</p>
</header>
<div class="layout">
  <form class="inputs" id="form" autocomplete="off">
    <h2 id="semTitle">Your semester</h2>
    <div class="settings">
      <label class="f">Plan from<input type="date" id="start"></label>
      <label class="f">Stress now<select id="stress"><option>Low</option><option>High</option></select></label>
      <label class="f">Max study h/day<input type="number" id="cap" min="1" max="16" value="6"></label>
    </div>
    <div id="courses"></div>
    <div class="actions">
      <button type="button" id="addCourse">Add a course</button>
      <button type="submit" class="primary">Build my plan</button>
    </div>
    <div id="err" role="alert"></div>
  </form>

  <main class="results" id="results" aria-live="polite">
    <h2>Study plan</h2>
    <div id="note"></div>
    <div class="legend">
      <span><i class="sw" style="background:var(--intense)"></i>Intense: 5h mandatory block</span>
      <span><i class="sw" style="background:var(--light)"></i>Light: 1h review</span>
      <span><i class="sw" style="background:repeating-linear-gradient(135deg,#D5DBE1 0 3px,#E6EAEE 3px 6px)"></i>Rest</span>
      <span><i class="sw" style="background:var(--ink)"></i>Exam</span>
    </div>
    <div class="scroll"><table class="grid" id="grid"></table></div>

    <div class="actions">
      <button type="button" class="primary" id="gimport">Add to Google Calendar</button>
      <button type="button" id="ics">Download .ics only</button>
      <span id="gstatus"></span>
    </div>
    <p class="mini">No account setup needed: this downloads the plan and opens Google Calendar's import page.
      Or use the Add link on any single block below to open a pre-filled Google event.</p>
    <details class="adv">
      <summary>Advanced: write straight to Google with the API</summary>
      <p class="mini">Needs a Google Cloud project and a credentials.json file (see the GoogleCalendar docstring in the script).</p>
      <button type="button" id="gcal">Write via Google API</button>
    </details>

    <section class="block">
      <h2>Why these choices</h2>
      <p class="mini" style="margin-top:0">Needed on final = the exam mark required to land on your target
        (heavier finals raise the stakes). Expected utility scores exam success against stress for
        the first day; the highest score wins.</p>
      <div class="scroll"><table class="why" id="status"></table></div>
      <div class="scroll" style="margin-top:14px"><table class="why" id="dayone"></table></div>
    </section>

    <section class="block">
      <h2>Calendar blocks</h2>
      <div id="events"></div>
    </section>
  </main>
</div>

<script>
const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
let lastResult = null;

function courseHTML(c) {
  const cons = [0, 1, 2].map(i => {
    const k = (c.concepts || [])[i] || {name: "", difficulty: "Easy"};
    return `<div class="row concept">
      <input class="cname" aria-label="Topic ${i + 1} name" placeholder="Topic ${i + 1}" value="${esc(k.name)}">
      <select class="cdiff" aria-label="Topic ${i + 1} difficulty">
        <option ${k.difficulty === "Easy" ? "selected" : ""}>Easy</option>
        <option ${k.difficulty === "Hard" ? "selected" : ""}>Hard</option></select></div>`;
  }).join("");
  return `<section class="course">
    <div class="course-head">
      <label class="f grow">Course<input name="name" value="${esc(c.name)}" placeholder="e.g. COSC 329"></label>
      <label class="f grow">Final exam<input type="datetime-local" name="exam" value="${esc(c.exam)}"></label>
      <button type="button" class="x" aria-label="Remove course" title="Remove course">&#10005;</button>
    </div>
    <div class="fields">
      <label class="f">Final worth %<input type="number" step="any" name="final_weight" value="${esc(c.final_weight)}"></label>
      <label class="f">Grade so far %<input type="number" step="any" name="current_grade" value="${esc(c.current_grade)}"></label>
      <label class="f">Target %<input type="number" step="any" name="target_grade" value="${esc(c.target_grade)}" placeholder="same as now"></label>
      <label class="f">Min exam % to pass<input type="number" step="any" name="min_exam_score" value="${esc(c.min_exam_score)}" placeholder="none"></label>
    </div>
    <details>
      <summary>Topics and assignments (optional)</summary>
      <p class="mini">Mark which topics feel Easy or Hard. If you list assignments, list all of them (their
        weights plus the final should add to 100%); they replace "Grade so far". Tag each to a topic so the planner
        knows how well you know it, and leave the grade blank if it isn't marked yet.</p>
      ${cons}
      <div class="assigns"></div>
      <button type="button" class="addA" style="margin-top:6px">Add assignment</button>
      <label class="f" style="margin-top:10px;max-width:160px">Exam length (hours)<input type="number" step="any" name="exam_hours" value="${esc(c.exam_hours)}" placeholder="3"></label>
    </details>
  </section>`;
}

function addAssign(sec, a = {}) {
  const row = document.createElement("div");
  row.className = "row assign";
  row.innerHTML = `<input class="aname" aria-label="Assignment name" placeholder="Name" value="${esc(a.name)}">
    <input class="aw" type="number" step="any" aria-label="Weight %" placeholder="Worth %" value="${esc(a.weight)}">
    <input class="ag" type="number" step="any" aria-label="Grade %" placeholder="Grade %" value="${esc(a.grade)}">
    <select class="at" aria-label="Topic"><option value="">no topic</option>
      <option value="0">Topic 1</option><option value="1">Topic 2</option><option value="2">Topic 3</option></select>
    <button type="button" class="x" aria-label="Remove assignment">&#10005;</button>`;
  if (a.concept !== undefined && a.concept !== null && a.concept !== "") {
    $(".at", row).value = String(a.concept);
  }
  $(".assigns", sec).appendChild(row);
}

function addCourse(c = {name: "", exam: "", final_weight: 40, concepts: []}) {
  const wrap = document.createElement("div");
  wrap.innerHTML = courseHTML(c);
  const sec = wrap.firstElementChild;
  $("#courses").appendChild(sec);
  (c.assignments || []).forEach(a => addAssign(sec, a));
}

document.addEventListener("click", e => {
  const sec = e.target.closest(".course");
  if (e.target.matches(".course-head .x")) sec.remove();
  else if (e.target.matches(".addA")) addAssign(sec);
  else if (e.target.matches(".assign .x")) e.target.closest(".assign").remove();
});
$("#addCourse").onclick = () => addCourse();

function readForm() {
  const courses = [...document.querySelectorAll(".course")].map(sec => {
    const g = n => $(`[name=${n}]`, sec).value;
    return {
      name: g("name"), exam: g("exam"), final_weight: g("final_weight"),
      current_grade: g("current_grade"), target_grade: g("target_grade"),
      min_exam_score: g("min_exam_score"), exam_hours: g("exam_hours"),
      concepts: [...sec.querySelectorAll(".concept")].map(r => ({
        name: $(".cname", r).value, difficulty: $(".cdiff", r).value})),
      assignments: [...sec.querySelectorAll(".assign")].map(r => ({
        name: $(".aname", r).value, weight: $(".aw", r).value,
        grade: $(".ag", r).value, concept: $(".at", r).value}))
    };
  });
  return {start: $("#start").value, stress: $("#stress").value,
          max_study_hours_per_day: $("#cap").value, courses};
}

const fmtDay = iso => new Date(iso + "T00:00").toLocaleDateString("en-CA", {weekday: "short", month: "short", day: "numeric"});
const fmtDayParts = iso => { const d = new Date(iso + "T00:00");
  return [d.toLocaleDateString("en-CA", {weekday: "short"}), d.getDate()]; };
const hm = iso => iso.slice(11, 16);
const stampOf = s => s.replace(/[-:]/g, "").slice(0, 15);
const gLink = e => "https://calendar.google.com/calendar/render?action=TEMPLATE&text=" + encodeURIComponent(e.title) +
  "&dates=" + stampOf(e.start) + "/" + stampOf(e.end) + "&ctz=America/Vancouver&details=" + encodeURIComponent("Planned by the finals planner");
const IMPORT_URL = "https://calendar.google.com/calendar/u/0/r/settings/export";
const fmtExam = iso => new Date(iso).toLocaleString("en-CA", {month: "short", day: "numeric", hour: "numeric", minute: "2-digit"});

function render(r) {
  lastResult = r;
  const notes = [];
  if (r.skipped.length) notes.push("Already over, so skipped: " + r.skipped.join(", ") + ".");
  r.warnings.forEach(w => notes.push(w));
  $("#note").textContent = notes.join(" ");

  const head = r.days.map(d => { const [w, n] = fmtDayParts(d.date); return `<th scope="col">${w}<b>${n}</b></th>`; }).join("");
  const rows = r.grid.map((g, gi) => {
    const c = r.courses[gi];
    const tds = g.cells.map(x => {
      if (x.t === "exam") return `<td class="c-exam" title="Exam">${x.label}</td>`;
      if (x.t === "intense") return `<td class="c-intense">${x.h}h</td>`;
      if (x.t === "light") return `<td class="c-light">${x.h}h</td>`;
      if (x.t === "rest") return `<td class="c-rest">rest</td>`;
      return `<td class="c-done"></td>`;
    }).join("");
    return `<tr><th scope="row">${esc(g.course)}<small>exam ${fmtExam(c.exam)}</small></th>${tds}</tr>`;
  }).join("");
  const stressRow = r.days.map(d => `<td class="${d.stress === "High" ? "hi" : ""}">${d.stress || ""}</td>`).join("");
  const hoursRow = r.days.map(d => `<td>${d.hours ? d.hours + "h" : ""}</td>`).join("");
  $("#grid").innerHTML = `<thead><tr><th></th>${head}</tr></thead><tbody>${rows}</tbody>
    <tfoot><tr><th scope="row">Stress that day</th>${stressRow}</tr>
    <tr><th scope="row">Study hours</th>${hoursRow}</tr></tfoot>`;

  const st = r.courses.map(c => {
    let note = "";
    if (c.required > 100) note = "Target is out of reach on the exam alone; planned as high need.";
    else if (c.required <= 0) note = "Target already secured.";
    if (c.gate) note += ` Must score at least ${c.gate}% on the exam to pass the course.`;
    return `<tr><td><b>${esc(c.name)}</b></td><td>${c.avg}%</td><td>${c.final_weight}%</td><td>${c.target}%</td>
      <td>${c.required}%</td><td>${c.need}</td><td>x${c.stakes}</td><td>${c.hours}h</td></tr>` +
      (note ? `<tr><td class="note" colspan="8">${esc(c.name)}: ${esc(note.trim())}</td></tr>` : "");
  }).join("");
  $("#status").innerHTML = `<thead><tr><th>Course</th><th>Grade so far</th><th>Final worth</th><th>Target</th>
    <th>Needed on final</th><th>Need level</th><th>Stakes</th><th>Study planned</th></tr></thead><tbody>${st}</tbody>`;

  const d1 = r.dayone.map(c => `<tr><td><b>${esc(c.name)}</b></td>` + ["Intense", "Light", "Rest"].map(a =>
    `<td class="${c.best === a ? "best" : ""}">${c.eu[a]}${c.best === a ? " (best)" : ""}</td>`).join("") + `</tr>`).join("");
  $("#dayone").innerHTML = `<thead><tr><th>First day, expected utility</th><th>Intense</th><th>Light</th><th>Rest</th></tr></thead><tbody>${d1}</tbody>`;

  const byDay = {};
  r.events.forEach(e => (byDay[e.start.slice(0, 10)] ||= []).push(e));
  $("#events").innerHTML = Object.keys(byDay).sort().map(d => `<div class="day"><h3>${fmtDay(d)}</h3>` +
    byDay[d].map(e => `<div class="ev ${e.kind}"><time>${hm(e.start)}-${hm(e.end)}</time><span>${esc(e.title)}</span><a class="add" target="_blank" rel="noopener" href="${gLink(e)}">Add</a></div>`).join("") +
    `</div>`).join("");
  const box = $("#results"); box.classList.remove("fresh"); void box.offsetWidth; box.classList.add("fresh");
}

async function post(url, body) {
  const res = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Something went wrong");
  return data;
}

async function build() {
  $("#err").textContent = "";
  try { render(await post("/plan", readForm())); }
  catch (e) { $("#err").textContent = e.message; }
}
$("#form").addEventListener("submit", e => { e.preventDefault(); build(); });

$("#gcal").onclick = async () => {
  const s = $("#gstatus"); s.textContent = "Working... if this is your first time, approve access in the Google window.";
  try {
    const r = await post("/google", readForm());
    s.textContent = `Done: ${r.count} events added. Google Calendar is opening in a new tab.`;
  } catch (e) { s.textContent = e.message; }
};

function downloadIcs() {
  if (!lastResult) return false;
  const lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//FinalsPlanner//EN"];
  lastResult.events.forEach((e, i) => lines.push("BEGIN:VEVENT", `UID:planner-${i}@finals`,
    `DTSTAMP:${stampOf(e.start)}`, `DTSTART:${stampOf(e.start)}`, `DTEND:${stampOf(e.end)}`,
    `SUMMARY:${e.title.replace(/[,;]/g, " ")}`, "END:VEVENT"));
  lines.push("END:VCALENDAR");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\r\n")], {type: "text/calendar"}));
  a.download = "study_plan.ics"; a.click();
  return true;
}
$("#ics").onclick = () => { if (downloadIcs()) $("#gstatus").textContent = "Saved study_plan.ics to your Downloads."; };
$("#gimport").onclick = () => {
  if (!downloadIcs()) return;
  window.open(IMPORT_URL, "_blank", "noopener");
  $("#gstatus").textContent = "study_plan.ics downloaded. In the Google Calendar tab: Import, choose that file, pick a calendar, click Import.";
};

fetch("/defaults").then(r => r.json()).then(d => {
  if (d.student) $("#semTitle").textContent = "Your semester (" + d.student + ")";
  $("#start").value = d.start; $("#stress").value = d.stress; $("#cap").value = d.max_study_hours_per_day;
  d.courses.forEach(addCourse);
  build();
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    args = sys.argv[1:]
    today = PRETEND_TODAY or dt.date.today()
    if "--today" in args:
        today = dt.date.fromisoformat(args[args.index("--today") + 1])
    print(f"(planner's date is {today:%a %b %d, %Y}; planning starts today)")
    if "--write-template" in args:
        tpl = demo_profiles(today)[DEMO_INDEX]
        with open(local_path("student_profile.json"), "w") as f:
            json.dump(tpl, f, indent=2)
        print("Wrote student_profile.json - edit grades, weights, exam dates, then run with --profile")
        sys.exit(0)

    cli_flags = ("--demo", "--all-demos", "--profile", "--google")
    if "--web" in args or not any(a in args for a in cli_flags):
        serve_web(today)
        sys.exit(0)

    infer = VariableElimination(build_network())
    start = today

    if "--profile" in args:
        with open(args[args.index("--profile") + 1]) as f:
            profile = json.load(f)
        cal = GoogleCalendar() if "--google" in args else MockCalendar("study_plan.ics")
        run_profile(infer, profile, cal, start)
    else:
        if "--google" in args and "--all-demos" in args:
            sys.exit("--google can't be combined with --all-demos (it would fill your real "
                     "calendar with made-up students).")
        profiles = demo_profiles(today)
        if "--all-demos" not in args:
            profiles = [profiles[DEMO_INDEX]]
        for prof in profiles:
            name = "".join(ch for ch in prof["student"].split()[0].lower() if ch.isalnum())
            cal = GoogleCalendar() if "--google" in args else MockCalendar(f"study_plan_{name}.ics")
            run_profile(infer, prof, cal, start)
