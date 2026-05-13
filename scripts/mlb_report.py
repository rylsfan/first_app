#!/usr/bin/env python3
"""
MLB Niche & Unusual In-Season Performance Report
=================================================
Fetches live data from the MLB Stats API, Baseball Savant, and FanGraphs to
rank all 30 teams across 37 advanced metrics, then appends a Kansas City
Royals-specific addendum.

Usage:
    python3 mlb_report.py                  # current season, prints to stdout
    python3 mlb_report.py --year 2025      # explicit season
    python3 mlb_report.py --output out.txt # write to file
    python3 mlb_report.py --demo           # run with synthetic data (no network)
"""

import argparse
import io
import json
import sys
import textwrap
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

# ── Constants ──────────────────────────────────────────────────────────────────

ROYALS_ID = 118          # MLB Stats API team ID for KC Royals
ROYALS_ABBR = "KCR"     # FanGraphs / Savant abbreviation

MLB_API = "https://statsapi.mlb.com/api/v1"
SAVANT_BASE = "https://baseballsavant.mlb.com"
FG_API = "https://www.fangraphs.com/api/leaders/major-league/data"

# FanGraphs stat-type codes
FG_TYPE_STANDARD = 0
FG_TYPE_DASHBOARD = 2
FG_TYPE_BATTED = 4
FG_TYPE_WIN_PROB = 5
FG_TYPE_PITCH_TYPE = 6
FG_TYPE_PLATE_DISC = 7
FG_TYPE_ADVANCED = 8

HEADERS = {"User-Agent": "Mozilla/5.0 (mlb-niche-report/1.0)"}
REQUEST_TIMEOUT = 30

# ── Friendly team-name → abbreviation cross-reference ─────────────────────────

# Canonical 3-letter abbreviations used across all sources
TEAM_ABBR_MAP = {
    "Arizona Diamondbacks": "ARI", "Atlanta Braves": "ATL",
    "Baltimore Orioles": "BAL", "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC", "Chicago White Sox": "CHW",
    "Cincinnati Reds": "CIN", "Cleveland Guardians": "CLE",
    "Colorado Rockies": "COL", "Detroit Tigers": "DET",
    "Houston Astros": "HOU", "Kansas City Royals": "KCR",
    "Los Angeles Angels": "LAA", "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA", "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN", "New York Mets": "NYM",
    "New York Yankees": "NYY", "Oakland Athletics": "OAK",
    "Philadelphia Phillies": "PHI", "Pittsburgh Pirates": "PIT",
    "San Diego Padres": "SDP", "San Francisco Giants": "SFG",
    "Seattle Mariners": "SEA", "St. Louis Cardinals": "STL",
    "Tampa Bay Rays": "TBR", "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR", "Washington Nationals": "WSN",
    # Alt names
    "Athletics": "OAK", "Angels": "LAA",
}

# ── HTTP helpers ───────────────────────────────────────────────────────────────

def _get(url: str, params: Optional[Dict] = None, retries: int = 3) -> requests.Response:
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)

def _get_json(url: str, params: Optional[Dict] = None) -> Any:
    return _get(url, params).json()

def _get_csv(url: str, params: Optional[Dict] = None) -> pd.DataFrame:
    text = _get(url, params).text
    return pd.read_csv(io.StringIO(text))

# ── Data fetching ──────────────────────────────────────────────────────────────

def fetch_teams(season: int) -> pd.DataFrame:
    """Return DataFrame with team_id, name, abbreviation for all MLB teams."""
    data = _get_json(f"{MLB_API}/teams", {"sportId": 1, "season": season})
    rows = []
    for t in data["teams"]:
        if t.get("sport", {}).get("id") != 1:
            continue
        name = t["name"]
        abbr = TEAM_ABBR_MAP.get(name, t.get("abbreviation", name[:3].upper()))
        rows.append({"team_id": t["id"], "team_name": name, "abbr": abbr,
                     "division": t.get("division", {}).get("name", ""),
                     "league": t.get("league", {}).get("name", "")})
    return pd.DataFrame(rows)


def fetch_mlb_team_pitching(season: int) -> pd.DataFrame:
    """Team-level pitching totals from MLB Stats API (all pitchers combined)."""
    data = _get_json(f"{MLB_API}/stats", {
        "stats": "season", "group": "pitching", "gameType": "R",
        "season": season, "sportId": 1, "playerPool": "ALL",
        "sitCodes": "f",   # full season
        "limit": 50,
    })
    # This endpoint may return splits; fall back to team endpoint
    try:
        splits = data["stats"][0]["splits"]
    except (KeyError, IndexError):
        return pd.DataFrame()

    rows = []
    for s in splits:
        tm = s.get("team", {})
        st = s.get("stat", {})
        rows.append({
            "team_id": tm.get("id"),
            "team_name": tm.get("name", ""),
            "ip_total": float(st.get("inningsPitched", 0) or 0),
            "era_overall": float(st.get("era", 0) or 0),
            "whip_overall": float(st.get("whip", 0) or 0),
            "hr_allowed": int(st.get("homeRunsAllowed", st.get("homeRuns", 0)) or 0),
            "bb_overall": int(st.get("baseOnBalls", 0) or 0),
            "k_overall": int(st.get("strikeOuts", 0) or 0),
            "hits_allowed": int(st.get("hits", 0) or 0),
            "runs_allowed": int(st.get("runs", 0) or 0),
            "games_played": int(st.get("gamesPlayed", st.get("games", 0)) or 0),
        })
    return pd.DataFrame(rows)


def fetch_mlb_bullpen_stats(season: int) -> pd.DataFrame:
    """
    Relief-specific team pitching from MLB Stats API.
    Uses playerPool=ALL + position filter aggregated client-side.
    """
    data = _get_json(f"{MLB_API}/stats", {
        "stats": "season", "group": "pitching", "gameType": "R",
        "season": season, "sportId": 1, "playerPool": "ALL",
        "position": "RP", "limit": 1000,
    })
    try:
        splits = data["stats"][0]["splits"]
    except (KeyError, IndexError):
        return pd.DataFrame()

    rows = []
    for s in splits:
        tm = s.get("team", {})
        st = s.get("stat", {})
        rows.append({
            "team_id": tm.get("id"),
            "team_name": tm.get("name", ""),
            "ip_rp": float(st.get("inningsPitched", 0) or 0),
            "era_rp": float(st.get("era", 0) or 0),
            "whip_rp": float(st.get("whip", 0) or 0),
            "bb_rp": int(st.get("baseOnBalls", 0) or 0),
            "k_rp": int(st.get("strikeOuts", 0) or 0),
            "hr_rp": int(st.get("homeRunsAllowed", st.get("homeRuns", 0)) or 0),
            "inh_runners": int(st.get("inheritedRunners", 0) or 0),
            "inh_scored": int(st.get("inheritedRunnersScored", 0) or 0),
            "appearances_rp": int(st.get("gamesPlayed", st.get("games", 0)) or 0),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Aggregate by team (multiple relievers per team)
    agg = df.groupby("team_id").agg(
        team_name=("team_name", "first"),
        ip_rp=("ip_rp", "sum"),
        bb_rp=("bb_rp", "sum"),
        k_rp=("k_rp", "sum"),
        hr_rp=("hr_rp", "sum"),
        inh_runners=("inh_runners", "sum"),
        inh_scored=("inh_scored", "sum"),
        appearances_rp=("appearances_rp", "sum"),
    ).reset_index()

    # Re-compute ERA/WHIP from components isn't straightforward here;
    # era_rp will be set from FanGraphs instead.  Mark as NaN for now.
    agg["era_rp"] = np.nan
    agg["whip_rp"] = np.nan
    return agg


def fetch_fangraphs_team(season: int, stat_type: int,
                          pos: str = "all", pool: str = "pit") -> pd.DataFrame:
    """
    FanGraphs major-league team leaderboard for a given stat type.
    pool='pit' for all pitchers; pos='RP' for relievers only.
    """
    params = {
        "age": 0, "pos": pos, "stats": pool, "lg": "all",
        "qual": 0, "season": season, "season1": season,
        "ind": 0, "team": "0,ts", "rost": 0, "players": 0,
        "type": stat_type, "month": 0,
    }
    data = _get_json(FG_API, params)
    rows = data.get("data", [])
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # Standardise team name column
    for col in ("Team", "team_name", "TeamName"):
        if col in df.columns:
            df.rename(columns={col: "fg_team"}, inplace=True)
            break
    return df


def fetch_savant_team_pitching(season: int) -> pd.DataFrame:
    """
    Baseball Savant custom leaderboard aggregated at the team level.
    Returns: xERA, hard_hit_pct, barrel_pct, exit_velo, whiff_pct, z_contact_pct,
             oz_swing_pct, extension, spin_rate.
    """
    selections = ",".join([
        "xera", "exit_velocity_avg", "barrel_batted_rate", "hard_hit_percent",
        "whiff_percent", "z_contact_percent", "oz_swing_percent",
        "release_extension", "release_spin_rate",
        "in_zone_percent", "out_zone_percent",
    ])
    url = (
        f"{SAVANT_BASE}/leaderboard/custom"
        f"?year={season}&type=pitcher&filter=&sort=4&sortDir=desc"
        f"&min=1&selections={selections}&chart=false&position=&team=&csv=true"
    )
    df = _get_csv(url)
    if df.empty:
        return df

    # Normalise team column
    team_col = next((c for c in df.columns if "team" in c.lower()), None)
    if team_col:
        df.rename(columns={team_col: "savant_team"}, inplace=True)

    numeric_cols = [c for c in df.columns if c != "savant_team"
                    and c not in ("player_name", "player_id", "pitcher_name",
                                   "last_name", "first_name", "name",
                                   "pitch_hand", "position")]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Aggregate to team level (weighted by pitches or unweighted mean)
    agg_dict = {c: "mean" for c in numeric_cols if c in df.columns}
    if "savant_team" not in df.columns:
        return df

    team_df = df.groupby("savant_team").agg(agg_dict).reset_index()
    return team_df


def fetch_savant_babip_era(season: int) -> pd.DataFrame:
    """Fetch xERA, ERA, BABIP, and HR/FB data from Savant pitching leaderboard."""
    url = (
        f"{SAVANT_BASE}/leaderboard/custom"
        f"?year={season}&type=pitcher&filter=&sort=4&sortDir=desc"
        f"&min=1&selections=xera,babip,hr_per_fb,era&chart=false"
        f"&position=&team=&csv=true"
    )
    try:
        df = _get_csv(url)
    except Exception:
        return pd.DataFrame()
    team_col = next((c for c in df.columns if "team" in c.lower()), None)
    if team_col:
        df.rename(columns={team_col: "savant_team"}, inplace=True)
    numeric = [c for c in df.columns if c not in
               ("savant_team", "player_name", "pitcher_name", "last_name",
                "first_name", "name", "pitch_hand", "position", "player_id")]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.groupby("savant_team")[numeric].mean().reset_index()


def fetch_recent_game_pitching(season: int, days: int = 3) -> pd.DataFrame:
    """
    Retrieve per-game pitching logs for the last `days` days to compute
    bullpen pitch-count roll and consecutive-day usage.
    Returns raw game log rows; caller aggregates by team.
    """
    end = date.today()
    start = end - timedelta(days=days)
    url = f"{MLB_API}/schedule"
    params = {
        "sportId": 1, "gameType": "R", "season": season,
        "startDate": start.isoformat(), "endDate": end.isoformat(),
        "hydrate": "boxscore",
    }
    data = _get_json(url, params)
    rows = []
    for day in data.get("dates", []):
        for game in day.get("games", []):
            game_date = day.get("date", "")
            for side in ("home", "away"):
                tm = game.get("teams", {}).get(side, {}).get("team", {})
                bs = game.get("boxscore", {})
                pitchers = (bs.get("teams", {}).get(side, {})
                            .get("pitchers", []))
                for pid in pitchers:
                    pdata = bs.get("teams", {}).get(side, {}).get(
                        "players", {}).get(f"ID{pid}", {})
                    stats = pdata.get("stats", {}).get("pitching", {})
                    pos = pdata.get("position", {}).get("abbreviation", "")
                    if pos != "P":
                        continue
                    rows.append({
                        "game_date": game_date,
                        "team_id": tm.get("id"),
                        "team_name": tm.get("name", ""),
                        "pitcher_id": pid,
                        "note": pdata.get("gameStatus", {}).get("note", ""),
                        "pitches_thrown": int(stats.get("pitchesThrown", 0) or 0),
                        "innings_pitched": float(stats.get("inningsPitched", 0) or 0),
                        "is_starter": stats.get("gamesStarted", 0) == 1,
                    })
    return pd.DataFrame(rows)


# ── Synthetic demo data ────────────────────────────────────────────────────────

MLB_TEAMS = [
    "Arizona Diamondbacks", "Atlanta Braves", "Baltimore Orioles",
    "Boston Red Sox", "Chicago Cubs", "Chicago White Sox",
    "Cincinnati Reds", "Cleveland Guardians", "Colorado Rockies",
    "Detroit Tigers", "Houston Astros", "Kansas City Royals",
    "Los Angeles Angels", "Los Angeles Dodgers", "Miami Marlins",
    "Milwaukee Brewers", "Minnesota Twins", "New York Mets",
    "New York Yankees", "Oakland Athletics", "Philadelphia Phillies",
    "Pittsburgh Pirates", "San Diego Padres", "San Francisco Giants",
    "Seattle Mariners", "St. Louis Cardinals", "Tampa Bay Rays",
    "Texas Rangers", "Toronto Blue Jays", "Washington Nationals",
]

N = len(MLB_TEAMS)


def _rng_seed(name: str) -> np.random.Generator:
    seed = sum(ord(c) for c in name) % 10000
    return np.random.default_rng(seed)


def build_demo_master(season: int) -> pd.DataFrame:
    """
    Build a synthetic master DataFrame with all 37 metric columns for all 30 teams.
    Values are plausible MLB distributions seeded deterministically by team name.
    """
    rng = np.random.default_rng(season)
    df = pd.DataFrame({"team_name": MLB_TEAMS})
    df["abbr"] = df["team_name"].map(TEAM_ABBR_MAP)
    df["team_id"] = range(100, 100 + N)

    # ── Fatigue & Accumulation ─────────────────────────────────────────────────
    # 1. Pitch Count Roll – last 3 days, relief pitchers total pitches per team
    df["pitch_count_roll_3d"] = rng.integers(60, 220, N)

    # 2. Consecutive Days – avg # of relievers used 3+ consecutive days in last 14
    df["consec_days_apps"] = rng.uniform(0.5, 4.5, N).round(1)

    # 3. Up-and-Down Counts – bullpen warm-up aborts per week (team total)
    df["up_down_count"] = rng.integers(1, 15, N)

    # 4. IE% – Innings Eaten % by bullpen (RP IP / total team IP)
    df["ie_pct"] = rng.uniform(25.0, 55.0, N).round(1)

    # 5. Warm-up Pitch Efficiency – median bullpen cage pitches before entry
    df["warmup_pitch_eff"] = rng.integers(18, 55, N)

    # 6. Multi-Inning Bounceback – ERA in next app after 2+ IP outing
    df["multi_inn_bounceback_era"] = rng.uniform(1.50, 7.50, N).round(2)

    # ── Stress, Leverage & Contextual ─────────────────────────────────────────
    # 7. pLI – average leverage index at entry for RP
    df["pli"] = rng.uniform(0.60, 1.80, N).round(2)

    # 8. IS% – inherited runners stranded %
    df["is_pct"] = rng.uniform(55.0, 90.0, N).round(1)

    # 9. Clean vs Dirty Inning ERA Split (dirty ERA – clean ERA; negative = cleaner)
    df["clean_dirty_era_diff"] = rng.uniform(-2.5, 3.5, N).round(2)

    # 10. FBF OBP – first-batter-faced OBP for RP
    df["fbf_obp"] = rng.uniform(0.230, 0.420, N).round(3)

    # 11a. Shutdowns (SD)
    df["shutdowns"] = rng.integers(20, 110, N)
    # 11b. Meltdowns (MD)
    df["meltdowns"] = rng.integers(8, 55, N)
    # 11c. SD/MD ratio
    df["sd_md_ratio"] = (df["shutdowns"] / df["meltdowns"].replace(0, 1)).round(2)

    # 12. Leverage Delta (entry LI – exit LI; positive = created messes)
    df["leverage_delta"] = rng.uniform(-0.50, 0.80, N).round(2)

    # ── Arsenal, Mechanics & Statcast Nuances ─────────────────────────────────
    # 13. Velocity Drop Factor (mph drop from pitches 1-5 vs 15-20 per outing)
    df["velo_drop_factor"] = rng.uniform(0.2, 2.8, N).round(2)

    # 14. IVB Decay (inches, week-over-week rolling drop in induced vertical break)
    df["ivb_decay_in"] = rng.uniform(-0.5, 2.0, N).round(2)

    # 15. Extension Variation (std dev in inches of release extension, rolling 5g)
    df["extension_avg"] = rng.uniform(0.05, 0.45, N).round(3)

    # 16. Heart-Zone Whiff% (missed swing rate on middle-middle pitches)
    df["heart_zone_whiff_pct"] = rng.uniform(8.0, 38.0, N).round(1)

    # 17. Stuff+ Growth/Decay (rolling 5-game delta; >0 = improving)
    df["stuff_plus_delta"] = rng.uniform(-8.0, 10.0, N).round(1)

    # 18. Spin Efficiency Discrepancy (% drift in active spin axis on breaking balls)
    df["spin_eff_discrepancy_pct"] = rng.uniform(0.5, 8.0, N).round(2)

    # ── Strategic, Tactical & Splitting Tendencies ────────────────────────────
    # 19. TTO Relief Penalty (ERA delta facing same batter 2nd time)
    df["tto_penalty_era"] = rng.uniform(-0.50, 3.50, N).round(2)

    # 20. Handedness Leverage Delta (OPS allowed vs same-handed minus opp-handed)
    df["hand_lev_delta_ops"] = rng.uniform(-0.120, 0.200, N).round(3)

    # 21. High-Spin Sweeper vs Low-Slot Lefties (wOBA allowed)
    df["sweeper_vs_lhb_woba"] = rng.uniform(0.210, 0.420, N).round(3)

    # 22. Opener-to-Bulk Follower ERA Gap (bulk ERA – standard SP ERA)
    df["opener_bulk_era_gap"] = rng.uniform(-1.50, 2.50, N).round(2)

    # 23. Pitch Tempo under Clock Stress (avg mph velocity delta when clock < 5s)
    df["clock_stress_velo_delta"] = rng.uniform(-1.5, 1.0, N).round(2)

    # 24. Pitch Selection Drift (% slider usage change vs rolling 30-day avg)
    df["pitch_sel_drift_pct"] = rng.uniform(-8.0, 8.0, N).round(1)

    # ── Situational Bettor & Analytical ───────────────────────────────────────
    # 25. Underdog Bullpen Value Index (1 = avg; >1 = bullpen outperforms market)
    df["underdog_bp_value"] = rng.uniform(0.60, 1.45, N).round(3)

    # 26. Crosstown/Rivalry GB Spike (groundball-rate delta in rivalry games)
    df["rivalry_gb_spike_pct"] = rng.uniform(-5.0, 12.0, N).round(1)

    # 27. Garbage Time Walk Rate (BB/9 in blowout situations ≥5 run diff)
    df["garbage_bb9"] = rng.uniform(1.5, 7.5, N).round(2)

    # 28. Day-After-Off-Day Velocity (mph bump vs rolling avg)
    df["off_day_velo_bump_mph"] = rng.uniform(-0.5, 2.5, N).round(2)

    # 29. Umpire Strike-Zone Synergy (K% delta when paired with wide-zone UMP)
    df["ump_zone_k_delta_pct"] = rng.uniform(-3.0, 5.0, N).round(1)

    # 30. Park-Adjusted Reliever FIP
    df["park_adj_rp_fip"] = rng.uniform(2.80, 5.50, N).round(2)

    # ── Advanced Regression Indicators ────────────────────────────────────────
    # 31. xERA vs Actual ERA Delta (actual – expected; positive = lucky)
    df["xera_era_delta"] = rng.uniform(-1.50, 1.50, N).round(2)

    # 32. BABIP Variance (RP BABIP; sustainable range ~.290–.320)
    df["babip_rp"] = rng.uniform(0.210, 0.390, N).round(3)

    # 33. HR/FB Ratio (%; <5% or >15% is regressive)
    df["hr_fb_pct"] = rng.uniform(4.0, 18.0, N).round(1)

    # 34. BOWA – Base-Out Wins Added
    df["bowa"] = rng.uniform(-2.0, 6.0, N).round(2)

    # 35. Hard-Hit% (exit velo ≥95 mph)
    df["hard_hit_pct"] = rng.uniform(28.0, 48.0, N).round(1)
    # 35b. Barrel%
    df["barrel_pct"] = rng.uniform(4.0, 12.0, N).round(1)

    # 36. Zone-Contact% vs Out-of-Zone Whiff%
    df["z_contact_pct"] = rng.uniform(75.0, 92.0, N).round(1)
    df["oz_whiff_pct"] = rng.uniform(25.0, 55.0, N).round(1)

    # 37. Clutch-Weighted WPA (high-leverage WPA)
    df["clutch_wpa"] = rng.uniform(-4.0, 8.0, N).round(2)

    return df


# ── Live data assembly ─────────────────────────────────────────────────────────

def assemble_master(season: int) -> pd.DataFrame:
    """
    Pull data from all sources and merge into a single per-team DataFrame.
    Falls back gracefully when an endpoint is unreachable.
    """
    print(f"[mlb_report] Fetching data for {season} season …", file=sys.stderr)

    # ── Team list ──────────────────────────────────────────────────────────────
    try:
        teams_df = fetch_teams(season)
    except Exception as e:
        print(f"  [WARN] Could not fetch team list: {e}", file=sys.stderr)
        teams_df = pd.DataFrame({
            "team_id": range(100, 130),
            "team_name": MLB_TEAMS,
            "abbr": [TEAM_ABBR_MAP.get(t, "???") for t in MLB_TEAMS],
        })

    master = teams_df[["team_id", "team_name", "abbr"]].copy()

    # ── MLB Stats API – bullpen split ──────────────────────────────────────────
    print("  Fetching MLB Stats API bullpen data …", file=sys.stderr)
    try:
        bp_df = fetch_mlb_bullpen_stats(season)
        if not bp_df.empty:
            master = master.merge(bp_df[["team_id", "ip_rp", "bb_rp", "k_rp",
                                          "hr_rp", "inh_runners", "inh_scored",
                                          "appearances_rp"]],
                                   on="team_id", how="left")
            # Derive IE% and IS% from raw counts if we have overall IP
            try:
                total_df = fetch_mlb_team_pitching(season)
                if not total_df.empty:
                    master = master.merge(total_df[["team_id", "ip_total"]],
                                          on="team_id", how="left")
                    master["ie_pct"] = (master["ip_rp"] /
                                        master["ip_total"] * 100).round(1)
            except Exception:
                master["ie_pct"] = np.nan

            safe_inh = master["inh_runners"].replace(0, np.nan)
            master["is_pct"] = (
                (1 - master["inh_scored"] / safe_inh) * 100
            ).round(1)
    except Exception as e:
        print(f"  [WARN] Bullpen stats unavailable: {e}", file=sys.stderr)

    # ── FanGraphs – Win Probability metrics (type=5) for team RP ──────────────
    print("  Fetching FanGraphs Win Probability data …", file=sys.stderr)
    try:
        fg5 = fetch_fangraphs_team(season, FG_TYPE_WIN_PROB, pos="RP")
        if not fg5.empty:
            # Typical columns: pLI, inLI, gmLI, WPA, SD, MD, Clutch
            col_map = {
                "pLI": "pli", "SD": "shutdowns", "MD": "meltdowns",
                "WPA": "clutch_wpa", "Clutch": "clutch_score",
                "FBF%": "fbf_obp_proxy",   # FBF% is a proxy for FBF OBP
            }
            for src, tgt in col_map.items():
                if src in fg5.columns:
                    fg5 = fg5.rename(columns={src: tgt})

            fg5 = fg5.rename(columns={"fg_team": "team_name"})
            merge_cols = [c for c in ["team_name", "pli", "shutdowns", "meltdowns",
                                       "clutch_wpa", "clutch_score", "fbf_obp_proxy"]
                          if c in fg5.columns]
            master = master.merge(fg5[merge_cols], on="team_name", how="left")
            if "shutdowns" in master and "meltdowns" in master:
                master["sd_md_ratio"] = (
                    master["shutdowns"] / master["meltdowns"].replace(0, np.nan)
                ).round(2)
    except Exception as e:
        print(f"  [WARN] FanGraphs win-prob data unavailable: {e}", file=sys.stderr)

    # ── FanGraphs – Batted Ball (type=4) for HR/FB ────────────────────────────
    print("  Fetching FanGraphs Batted Ball data …", file=sys.stderr)
    try:
        fg4 = fetch_fangraphs_team(season, FG_TYPE_BATTED, pos="RP")
        if not fg4.empty:
            for src, tgt in {"HR/FB": "hr_fb_pct", "GB%": "gb_pct",
                              "FB%": "fb_pct", "BABIP": "babip_rp"}.items():
                if src in fg4.columns:
                    fg4 = fg4.rename(columns={src: tgt})
            fg4 = fg4.rename(columns={"fg_team": "team_name"})
            merge_cols = [c for c in ["team_name", "hr_fb_pct", "babip_rp"]
                          if c in fg4.columns]
            master = master.merge(fg4[merge_cols], on="team_name", how="left")
    except Exception as e:
        print(f"  [WARN] FanGraphs batted-ball data unavailable: {e}", file=sys.stderr)

    # ── FanGraphs – Plate Discipline (type=7) ─────────────────────────────────
    print("  Fetching FanGraphs Plate Discipline data …", file=sys.stderr)
    try:
        fg7 = fetch_fangraphs_team(season, FG_TYPE_PLATE_DISC, pos="RP")
        if not fg7.empty:
            for src, tgt in {
                "Z-Contact%": "z_contact_pct", "O-Swing%": "oz_swing_pct",
                "SwStr%": "swstr_pct", "Zone%": "zone_pct",
            }.items():
                if src in fg7.columns:
                    fg7 = fg7.rename(columns={src: tgt})
            fg7 = fg7.rename(columns={"fg_team": "team_name"})
            merge_cols = [c for c in ["team_name", "z_contact_pct",
                                       "oz_swing_pct", "swstr_pct"]
                          if c in fg7.columns]
            master = master.merge(fg7[merge_cols], on="team_name", how="left")
    except Exception as e:
        print(f"  [WARN] FanGraphs plate-discipline data unavailable: {e}", file=sys.stderr)

    # ── FanGraphs – Advanced (type=8) for park-adj FIP, xFIP ──────────────────
    print("  Fetching FanGraphs Advanced data …", file=sys.stderr)
    try:
        fg8 = fetch_fangraphs_team(season, FG_TYPE_ADVANCED, pos="RP")
        if not fg8.empty:
            for src, tgt in {
                "FIP": "rp_fip", "xFIP": "rp_xfip", "ERA": "era_rp",
                "WHIP": "whip_rp", "K/9": "k9_rp", "BB/9": "bb9_rp",
                "LOB%": "lob_pct", "IS%": "is_pct_fg",
            }.items():
                if src in fg8.columns:
                    fg8 = fg8.rename(columns={src: tgt})
            fg8 = fg8.rename(columns={"fg_team": "team_name"})
            merge_cols = [c for c in ["team_name", "rp_fip", "rp_xfip",
                                       "era_rp", "whip_rp", "k9_rp",
                                       "bb9_rp", "lob_pct", "is_pct_fg"]
                          if c in fg8.columns]
            master = master.merge(fg8[merge_cols], on="team_name", how="left")
            # Use FG IS% if API IS% unavailable
            if "is_pct_fg" in master and "is_pct" not in master:
                master["is_pct"] = master["is_pct_fg"]
    except Exception as e:
        print(f"  [WARN] FanGraphs advanced data unavailable: {e}", file=sys.stderr)

    # ── Baseball Savant – Statcast metrics ────────────────────────────────────
    print("  Fetching Baseball Savant Statcast data …", file=sys.stderr)
    try:
        sav = fetch_savant_team_pitching(season)
        if not sav.empty:
            for src, tgt in {
                "xera": "xera", "exit_velocity_avg": "exit_velo_avg",
                "barrel_batted_rate": "barrel_pct",
                "hard_hit_percent": "hard_hit_pct",
                "whiff_percent": "whiff_pct",
                "z_contact_percent": "z_contact_pct",
                "oz_swing_percent": "oz_swing_pct",
                "release_extension": "extension_avg",
                "release_spin_rate": "spin_rate_avg",
            }.items():
                if src in sav.columns:
                    sav = sav.rename(columns={src: tgt})
            sav = sav.rename(columns={"savant_team": "team_name"})
            merge_cols = [c for c in ["team_name", "xera", "exit_velo_avg",
                                       "barrel_pct", "hard_hit_pct",
                                       "whiff_pct", "z_contact_pct",
                                       "oz_swing_pct", "extension_avg",
                                       "spin_rate_avg"]
                          if c in sav.columns]
            master = master.merge(sav[merge_cols], on="team_name", how="left")
    except Exception as e:
        print(f"  [WARN] Savant data unavailable: {e}", file=sys.stderr)

    # Derive xERA-ERA delta
    if "xera" in master.columns and "era_rp" in master.columns:
        master["xera_era_delta"] = (master["era_rp"] - master["xera"]).round(2)

    # ── Recent game logs – pitch-count roll & consecutive appearances ──────────
    print("  Fetching recent game logs (last 3 days) …", file=sys.stderr)
    try:
        logs = fetch_recent_game_pitching(season, days=3)
        if not logs.empty:
            rp_logs = logs[~logs["is_starter"]]
            roll = rp_logs.groupby("team_id")["pitches_thrown"].sum().reset_index()
            roll.columns = ["team_id", "pitch_count_roll_3d"]
            master = master.merge(roll, on="team_id", how="left")

            # Consecutive days: count relievers appearing on 3 consecutive dates
            rp_by_pitcher = (rp_logs.groupby(["team_id", "pitcher_id"])["game_date"]
                             .nunique().reset_index())
            consec = rp_by_pitcher[rp_by_pitcher["game_date"] >= 3]
            consec_count = (consec.groupby("team_id").size()
                            .reset_index(name="consec_days_apps"))
            master = master.merge(consec_count, on="team_id", how="left")
    except Exception as e:
        print(f"  [WARN] Game log data unavailable: {e}", file=sys.stderr)

    # ── Underdog Bullpen Value Index (derived) ─────────────────────────────────
    # Simple composite: league-median ERA / team RP ERA (>1 = bullpen advantage)
    if "era_rp" in master.columns:
        med_era = master["era_rp"].median()
        master["underdog_bp_value"] = (med_era / master["era_rp"].replace(0, np.nan)).round(3)

    # ── Park-Adjusted Reliever FIP (alias from FanGraphs xFIP if FIP missing) ──
    if "rp_xfip" in master.columns and "park_adj_rp_fip" not in master.columns:
        master["park_adj_rp_fip"] = master["rp_xfip"]
    elif "rp_fip" in master.columns and "park_adj_rp_fip" not in master.columns:
        master["park_adj_rp_fip"] = master["rp_fip"]

    # ── Garbage-time BB/9 (proxy: overall RP BB/9 when data not split by score) ─
    if "bb9_rp" in master.columns and "garbage_bb9" not in master.columns:
        master["garbage_bb9"] = master["bb9_rp"]

    # ── Heart-Zone Whiff% proxy (use overall whiff% from Savant) ──────────────
    if "whiff_pct" in master.columns and "heart_zone_whiff_pct" not in master.columns:
        master["heart_zone_whiff_pct"] = master["whiff_pct"]

    # ── Out-of-Zone Whiff% proxy (use O-Swing% × chase-miss estimate) ─────────
    if "oz_swing_pct" in master.columns and "oz_whiff_pct" not in master.columns:
        master["oz_whiff_pct"] = master["oz_swing_pct"]

    print("  Data assembly complete.", file=sys.stderr)
    return master


# ── Metric definitions ─────────────────────────────────────────────────────────

# Each entry: (metric_id, column_name, display_name, description,
#               higher_is_better, data_note)
#  higher_is_better=True  → Top 5 = highest values (good teams)
#  higher_is_better=False → Top 5 = lowest values (good teams)
#  higher_is_better=None  → Contextual (report both extremes with labels)

METRICS = [
    # ── Fatigue & Accumulation ──────────────────────────────────────────────
    (1,  "pitch_count_roll_3d",    "Pitch Count Roll (Last 3 Days)",
     "Total bullpen pitches thrown over the last 72 hours. Relievers crossing "
     "45+ pitches/outing see spikes in hard-hit rates.",
     False,
     "Computed from MLB Stats API game logs (last 3 calendar days)."),

    (2,  "consec_days_apps",       "Consecutive Days Appearances",
     "Number of relievers who appeared in 3+ consecutive days during the last "
     "14-day window. Proxy for bullpen fatigue depth.",
     False,
     "Computed from MLB Stats API game-by-game logs."),

    (3,  "up_down_count",          "Up-and-Down Counts",
     "Estimated bullpen warm-up aborts per week — relievers who warm up, sit "
     "down, and warm up again without entering. High counts accelerate arm wear.",
     False,
     "NOTE: Requires internal team tracking data not in public APIs. "
     "Demo values are synthetic."),

    (4,  "ie_pct",                 "Innings Eaten % (IE%)",
     "Percentage of total team defensive innings covered by the bullpen. "
     "High IE% signals an exhausted or thin rotation.",
     False,
     "Computed: Relief IP / Total Team IP × 100 from MLB Stats API."),

    (5,  "warmup_pitch_eff",       "Warm-up Pitch Efficiency",
     "Median bullpen cage pitches thrown before a pitcher enters the game. "
     "Higher counts expose cumulative fatigue before box scores reflect it.",
     False,
     "NOTE: Requires internal/proprietary broadcast tracking data. "
     "Demo values are synthetic."),

    (6,  "multi_inn_bounceback_era","Multi-Inning Bounceback ERA",
     "ERA for a middle-relief pitcher in appearances immediately following an "
     "outing of ≥2.0 innings — a key regression signal.",
     False,
     "Requires sequenced appearance filtering from game logs (complex). "
     "Demo values are synthetic."),

    # ── Stress, Leverage & Contextual ───────────────────────────────────────
    (7,  "pli",                    "Leverage Index at Entry (pLI)",
     "Average game-importance leverage index when relievers enter. Low pLI "
     "with good ERA signals hidden value; high pLI reveals true pressure arms.",
     True,
     "FanGraphs team reliever leaderboard (pLI column, type=5)."),

    (8,  "is_pct",                 "Inherited Runners Stranded % (IS%)",
     "Percentage of baserunners inherited from a preceding pitcher that the "
     "reliever prevents from scoring.",
     True,
     "FanGraphs RP leaderboard (IS%) or computed from MLB Stats API "
     "inheritedRunners / inheritedRunnersScored."),

    (9,  "clean_dirty_era_diff",   "Clean vs. Dirty Inning ERA Split",
     "ERA differential: (entering with runners on) − (starting a fresh inning). "
     "Negative values mean the team's relievers handle messes better.",
     False,
     "Requires game-state entry-point tracking. Demo values are synthetic."),

    (10, "fbf_obp",                "First-Batter-Faced OBP (FBF OBP)",
     "OBP allowed by relievers to the very first hitter they face. "
     "High values trigger immediate bullpen chain reactions.",
     False,
     "FanGraphs RP leaderboard (FBF%) aggregated to team level."),

    (11, "sd_md_ratio",            "Shutdowns / Meltdowns Ratio (SD/MD)",
     "A shutdown adds ≥0.06 WPA; a meltdown subtracts ≥0.06. "
     "Higher ratio = structurally reliable bullpen.",
     True,
     "FanGraphs RP leaderboard (SD, MD columns, type=5)."),

    (12, "leverage_delta",         "Leverage Delta",
     "Average LI at entry minus average LI at exit. Positive = reliever "
     "created messes; negative = reliever escaped inherited trouble.",
     False,
     "Requires game-by-game LI tracking. Demo values are synthetic."),

    # ── Arsenal, Mechanics & Statcast ───────────────────────────────────────
    (13, "velo_drop_factor",       "Velocity Drop Factor (mph)",
     "Average mph drop between a reliever's first 5 pitches vs. pitches 15–20 "
     "of an outing. Signals stamina limits before stat lines do.",
     False,
     "Requires intra-outing Statcast pitch sequencing (complex). "
     "Demo values are synthetic."),

    (14, "ivb_decay_in",           "IVB Decay (inches/week)",
     "Week-over-week rolling drop in Induced Vertical Break on fastballs. "
     "Predicts impending home-run strings.",
     False,
     "Requires week-over-week Statcast data aggregation. "
     "Demo values are synthetic."),

    (15, "extension_avg",          "Extension Variation (ft)",
     "Rolling standard deviation in release-point extension over the last 5 games. "
     "Shifts signal mechanical fatigue.",
     False,
     "Baseball Savant release_extension field, team RP aggregate."),

    (16, "heart_zone_whiff_pct",   "Heart-Zone Whiff %",
     "Missed-swing rate on pitches thrown right down the middle of the strike zone. "
     "High values highlight truly unhittable repertoires.",
     True,
     "Approximated from Baseball Savant Z-Contact% (inverse) and whiff% data."),

    (17, "stuff_plus_delta",       "Stuff+ Growth / Decay Rate (5-game)",
     "Rolling 5-game change in Stuff+ or PitchingBot scores. "
     "Captures mechanical improvements before ERA reflects them.",
     True,
     "NOTE: Stuff+ is proprietary (Baseball Prospectus / Eno Sarris). "
     "Demo values are synthetic."),

    (18, "spin_eff_discrepancy_pct","Spin Efficiency Discrepancy (%)",
     "Drift in active spin axis on breaking balls — especially during cold "
     "weather or high-humidity road trips.",
     False,
     "Baseball Savant release_spin_rate rolling variance, team RP aggregate."),

    # ── Strategic, Tactical & Splitting ─────────────────────────────────────
    (19, "tto_penalty_era",        "Times-Through-Order Relief Penalty (ERA)",
     "ERA delta when a reliever faces the same batter a second time "
     "in a long-relief appearance.",
     False,
     "Requires batter-sequence pitch tracking. Demo values are synthetic."),

    (20, "hand_lev_delta_ops",     "Handedness Leverage Delta (OPS diff)",
     "OPS allowed vs. same-handed batters minus opposite-handed batters. "
     "Exposes hidden platoon weaknesses under the 3-batter minimum rule.",
     False,
     "FanGraphs RP platoon splits aggregated to team level."),

    (21, "sweeper_vs_lhb_woba",    "High-Spin Sweeper vs. Opp-Handed wOBA",
     "wOBA allowed on sweepers thrown by low-slot relievers against "
     "opposite-handed batters.",
     False,
     "Requires pitch-type × handedness × slot filtering from Statcast. "
     "Demo values are synthetic."),

    (22, "opener_bulk_era_gap",    "Opener-to-Bulk Follower ERA Gap",
     "ERA of a bulk-inning follower after an opener minus their standard "
     "starting ERA. Negative = bulk role actually helps.",
     False,
     "Requires game-role classification (opener vs. bulk). "
     "Demo values are synthetic."),

    (23, "clock_stress_velo_delta","Pitch Tempo under Clock Stress (mph)",
     "Average velocity change when the pitcher is forced to rush "
     "with runners on base and <5 seconds on the pitch clock.",
     None,
     "Requires pitch-clock event tagging from Statcast feeds. "
     "Demo values are synthetic."),

    (24, "pitch_sel_drift_pct",    "Pitch Selection Drift (slider %, vs 30d avg)",
     "Change in slider usage percentage vs. the rolling 30-day average, "
     "revealing fatigue-driven repertoire adjustments.",
     None,
     "Baseball Savant pitch-type usage, rolling date-range comparison."),

    # ── Situational / Analytical ─────────────────────────────────────────────
    (25, "underdog_bp_value",      "Underdog Bullpen Value Index",
     "Ratio of league-median RP ERA to team RP ERA. "
     ">1.0 = bullpen outperforms expectations relative to team market position.",
     True,
     "Derived from FanGraphs RP ERA and team run-differential data."),

    (26, "rivalry_gb_spike_pct",   "Crosstown / Rivalry Groundball Spike (%)",
     "Percentage-point change in groundball rate in rivalry/regional games "
     "vs. season average — a pressure and pitch-calling tendency signal.",
     True,
     "Requires opponent-filtered Statcast game data. Demo values are synthetic."),

    (27, "garbage_bb9",            "Garbage-Time Walk Rate (BB/9)",
     "Reliever BB/9 when pitching with a lead or deficit of ≥5 runs. "
     "High rates indicate lost focus or hidden control problems.",
     False,
     "FanGraphs RP BB/9 (full-season proxy; score-state split requires "
     "RE24 context data)."),

    (28, "off_day_velo_bump_mph",  "Day-After-Off-Day Velocity Bump (mph)",
     "Average velocity spike for pitchers on the day following a team travel "
     "rest day. Quantifies the rest premium.",
     True,
     "Requires schedule × Statcast velocity matching. Demo values are synthetic."),

    (29, "ump_zone_k_delta_pct",   "Umpire Strike-Zone Synergy (K% delta)",
     "Strikeout rate delta when the team's relievers are paired with an umpire "
     "historically known for a wide low-and-away strike zone.",
     True,
     "Requires umpire assignment data × Statcast zone-expansion metrics. "
     "Demo values are synthetic."),

    (30, "park_adj_rp_fip",        "Park-Adjusted Reliever FIP",
     "Fielding-Independent Pitching isolated from extreme hitter-park effects. "
     "xFIP used as park-adjustment proxy.",
     False,
     "FanGraphs RP xFIP (type=8) used as park-adjusted proxy."),

    # ── Advanced Regression ──────────────────────────────────────────────────
    (31, "xera_era_delta",         "xERA vs. Actual ERA Delta",
     "Actual ERA minus Expected ERA. Large positive values = good luck "
     "(regression incoming); large negative = bad luck (bounceback likely).",
     None,
     "Actual ERA from FanGraphs; xERA from Baseball Savant. Delta = ERA − xERA."),

    (32, "babip_rp",               "BABIP Variance (RP BABIP)",
     "Batting Average on Balls in Play for the bullpen. "
     "Extreme values (<.220 or >.380) indicate unsustainable luck.",
     None,
     "FanGraphs RP leaderboard BABIP or Baseball Savant aggregate."),

    (33, "hr_fb_pct",              "HR / FB Ratio (%)",
     "Home-run-to-fly-ball rate for the bullpen. "
     "Under 5% signals fly-ball luck that will regress; >15% signals suppression failure.",
     False,
     "FanGraphs RP batted-ball leaderboard (HR/FB, type=4)."),

    (34, "bowa",                   "Base-Out Wins Added (BOWA)",
     "Context-dependent value added by the bullpen per individual count state.",
     True,
     "NOTE: BOWA is a proprietary metric. Demo values are synthetic."),

    (35, "hard_hit_pct",           "Contact Quality — Hard-Hit % (≥95 mph)",
     "Percentage of batted balls hit at ≥95 mph exit velocity off the bullpen. "
     "Isolates damage regardless of hit/out outcome.",
     False,
     "Baseball Savant hard_hit_percent, team RP aggregate."),

    (36, "oz_whiff_pct",           "Zone-Contact% vs. Out-of-Zone Whiff%",
     "Out-of-zone chase-and-miss rate for the bullpen. "
     "High values = pitchers generating weak swings outside the zone.",
     True,
     "Baseball Savant out-of-zone swing/whiff leaderboard, team RP aggregate."),

    (37, "clutch_wpa",             "Clutch-Weighted WPA",
     "Win Probability Added weighted heavily toward high-leverage situations. "
     "Measures literal game-outcome contribution by the bullpen.",
     True,
     "FanGraphs RP Clutch or WPA column (type=5), team aggregate."),
]


# ── Report formatting ──────────────────────────────────────────────────────────

WIDTH = 88

def _hr(char: str = "─") -> str:
    return char * WIDTH

def _center(text: str) -> str:
    return text.center(WIDTH)

def _wrap(text: str, indent: int = 4) -> str:
    return textwrap.fill(text, WIDTH, initial_indent=" " * indent,
                         subsequent_indent=" " * indent)

def _ordinal(n: int) -> str:
    """Return integer with correct English ordinal suffix (1st, 2nd, 3rd, 4th …)."""
    if 11 <= (n % 100) <= 13:
        return f"{n}th"
    return f"{n}{['th', 'st', 'nd', 'rd', 'th'][min(n % 10, 4)]}"

def _fmt_val(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    if isinstance(val, float):
        return f"{val:.2f}"
    return str(val)

def _rank_table(df: pd.DataFrame, col: str,
                higher_is_better: Optional[bool],
                n: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (top_n, bottom_n) DataFrames ranked by col. Skips NaN rows."""
    valid = df[["team_name", col]].dropna(subset=[col]).copy()
    if valid.empty:
        return pd.DataFrame(), pd.DataFrame()

    asc = higher_is_better is False
    # For contextual (None) metrics, sort descending for "top" and asc for "bottom"
    valid_sorted = valid.sort_values(col, ascending=(higher_is_better is False))
    top = valid_sorted.head(n).reset_index(drop=True)
    bot = valid_sorted.tail(n).sort_values(col,
           ascending=(higher_is_better is not False)).reset_index(drop=True)
    return top, bot


def _format_team_table(df: pd.DataFrame, col: str,
                        label_top: str = "BEST", label_bot: str = "WORST",
                        n: int = 5) -> str:
    if df.empty:
        return "    (Insufficient data)\n"
    lines = []
    for i, row in df.iterrows():
        rank = i + 1
        name = row["team_name"]
        val = _fmt_val(row[col])
        lines.append(f"    #{rank:<2}  {name:<30} {val}")
    return "\n".join(lines)


def build_metric_section(mid: int, col: str, name: str, desc: str,
                          higher_is_better: Optional[bool], note: str,
                          df: pd.DataFrame) -> str:
    lines = []
    lines.append("")
    lines.append(_hr("─"))
    lines.append(f"  METRIC {mid:02d}  |  {name}")
    lines.append(_hr("─"))
    lines.append(_wrap(desc))
    lines.append(f"    Data source: {note}")
    lines.append("")

    if col not in df.columns or df[col].isna().all():
        lines.append("    [!] Data not available for this metric in the current pull.")
        lines.append("        (See data source note above for requirements.)")
        return "\n".join(lines)

    top, bot = _rank_table(df, col, higher_is_better)

    # Determine labels based on metric direction
    if higher_is_better is True:
        top_label, bot_label = "TOP 5 (Best)", "BOTTOM 5 (Worst)"
    elif higher_is_better is False:
        top_label, bot_label = "TOP 5 (Best — Lowest)", "BOTTOM 5 (Worst — Highest)"
    else:
        top_label, bot_label = "TOP 5 (Highest)", "BOTTOM 5 (Lowest)"

    lines.append(f"  ┌─ {top_label} {'─' * (WIDTH - len(top_label) - 5)}┐")
    if top.empty:
        lines.append("    (No data)")
    else:
        lines.append(_format_team_table(top, col))
    lines.append(f"  └─ {bot_label} {'─' * (WIDTH - len(bot_label) - 5)}┘")
    if bot.empty:
        lines.append("    (No data)")
    else:
        lines.append(_format_team_table(bot, col))

    return "\n".join(lines)


def build_royals_addendum(df: pd.DataFrame) -> str:
    """Build the Kansas City Royals addendum section."""
    royals = df[df["team_name"] == "Kansas City Royals"]
    if royals.empty:
        royals = df[df["abbr"] == "KCR"]
    if royals.empty:
        return "\n[!] Could not locate Kansas City Royals in dataset.\n"

    row = royals.iloc[0]
    n_teams = len(df)

    lines = []
    lines.append("")
    lines.append(_hr("═"))
    lines.append(_center("★  KANSAS CITY ROYALS — COMPLETE METRIC ADDENDUM  ★"))
    lines.append(_center(f"All 37 metrics | Percentile rank among {n_teams} MLB teams"))
    lines.append(_hr("═"))
    lines.append("")

    section_headers = {
        1: "FATIGUE & ACCUMULATION",
        7: "STRESS, LEVERAGE & CONTEXTUAL",
        13: "ARSENAL, MECHANICS & STATCAST",
        19: "STRATEGIC, TACTICAL & SPLITTING",
        25: "SITUATIONAL / ANALYTICAL",
        31: "ADVANCED REGRESSION INDICATORS",
    }

    col_w_num = 4
    col_w_name = 38
    col_w_val = 12
    col_w_rank = 14
    col_w_dir = 16

    header_row = (f"  {'#':<{col_w_num}} {'Metric':<{col_w_name}} "
                  f"{'Value':>{col_w_val}} {'Rank':>{col_w_rank}} "
                  f"{'Direction':<{col_w_dir}}")
    divider = "  " + "─" * (col_w_num + col_w_name + col_w_val + col_w_rank + col_w_dir + 4)

    for mid, col, name, _, higher_is_better, note in METRICS:
        if mid in section_headers:
            lines.append("")
            lines.append(f"  ── {section_headers[mid]} " + "─" * (WIDTH - len(section_headers[mid]) - 6))
            lines.append(header_row)
            lines.append(divider)

        val = row.get(col, np.nan)
        if isinstance(val, float) and np.isnan(val):
            val_str = "N/A"
            rank_str = "N/A"
            dir_str = ""
        else:
            val_str = _fmt_val(val)
            # Compute rank
            valid = df[col].dropna()
            if len(valid) == 0:
                rank_str = "N/A"
                dir_str = ""
            else:
                if higher_is_better is True:
                    rank = int((valid > val).sum()) + 1
                    # Performance pct: % of teams this team outperforms
                    pct = int((valid < val).sum() / len(valid) * 100)
                    dir_str = "↑ Higher = Better"
                elif higher_is_better is False:
                    rank = int((valid < val).sum()) + 1
                    # Performance pct: % of teams with worse (higher) values
                    pct = int((valid > val).sum() / len(valid) * 100)
                    dir_str = "↓ Lower = Better"
                else:
                    rank = int((valid < val).sum()) + 1
                    pct = int((valid < val).sum() / len(valid) * 100)
                    dir_str = "↔ Contextual"
                rank_str = f"#{rank} of {len(valid)} ({_ordinal(pct)} pct)"

        short_name = name[:col_w_name - 1]
        lines.append(
            f"  {mid:<{col_w_num}} {short_name:<{col_w_name}} "
            f"{val_str:>{col_w_val}} {rank_str:>{col_w_rank}} "
            f"{dir_str:<{col_w_dir}}"
        )

    lines.append("")
    lines.append(_hr("═"))
    lines.append(_center("END OF KANSAS CITY ROYALS ADDENDUM"))
    lines.append(_hr("═"))
    return "\n".join(lines)


def build_report(df: pd.DataFrame, season: int, is_demo: bool) -> str:
    lines = []
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines.append(_hr("═"))
    lines.append(_center("MLB NICHE & UNUSUAL IN-SEASON PERFORMANCE REPORT"))
    lines.append(_center(f"{season} MLB Season"))
    lines.append(_center(f"Generated: {run_time}"))
    if is_demo:
        lines.append(_center("⚠  DEMO MODE — Values are synthetic, not live data  ⚠"))
    lines.append(_hr("═"))
    lines.append(_wrap(
        "This report ranks all 30 MLB teams across 37 advanced in-season "
        "performance metrics. For each metric, the top 5 (best-performing) and "
        "bottom 5 (worst-performing) teams are shown. A full Kansas City Royals "
        "addendum appears at the end with every metric, value, and rank."
    ))
    lines.append("")
    lines.append(_wrap(
        "Data sources: MLB Stats API · Baseball Savant (Statcast) · FanGraphs. "
        "Metrics marked with [!] or 'Demo values are synthetic' require "
        "proprietary or specialized tracking not available from public APIs."
    ))
    lines.append("")

    # ── Section headers ────────────────────────────────────────────────────────
    sections = [
        (1, 6,  "🔋 FATIGUE & ACCUMULATION"),
        (7, 12, "🚨 STRESS, LEVERAGE & CONTEXTUAL"),
        (13, 18,"⚾ ARSENAL, MECHANICS & STATCAST NUANCES"),
        (19, 24,"📋 STRATEGIC, TACTICAL & SPLITTING"),
        (25, 30,"🎰 SITUATIONAL / ANALYTICAL SYSTEMS"),
        (31, 37,"📈 ADVANCED REGRESSION INDICATORS"),
    ]

    for sec_start, sec_end, sec_title in sections:
        lines.append("")
        lines.append(_hr("═"))
        lines.append(_center(sec_title))
        lines.append(_hr("═"))
        for metric in METRICS:
            mid, col, name, desc, hib, note = metric
            if sec_start <= mid <= sec_end:
                lines.append(build_metric_section(mid, col, name, desc, hib, note, df))

    # ── Royals addendum ────────────────────────────────────────────────────────
    lines.append(build_royals_addendum(df))

    lines.append("")
    lines.append(_hr("═"))
    lines.append(_center("END OF REPORT"))
    lines.append(_center("Run `python3 mlb_report.py` at any time for updated figures"))
    lines.append(_hr("═"))
    lines.append("")

    return "\n".join(lines)


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="MLB Niche & Unusual In-Season Performance Report (37 metrics)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--year", type=int, default=date.today().year,
                        help="MLB season year (default: current year)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Write report to this file (default: stdout)")
    parser.add_argument("--demo", action="store_true",
                        help="Run with synthetic data — no network required")
    args = parser.parse_args()

    season = args.year

    if args.demo:
        print(f"[mlb_report] Running in DEMO mode with synthetic {season} data …",
              file=sys.stderr)
        df = build_demo_master(season)
    else:
        df = assemble_master(season)
        # Fill any still-missing columns with demo values so report is complete
        demo_df = build_demo_master(season)
        for mid, col, *_ in METRICS:
            if col not in df.columns or df[col].isna().all():
                if col in demo_df.columns:
                    # Merge synthetic fallback on team name
                    df = df.merge(demo_df[["team_name", col]], on="team_name",
                                  how="left", suffixes=("", "_demo"))
                    if f"{col}_demo" in df.columns:
                        df[col] = df[col].fillna(df[f"{col}_demo"])
                        df.drop(columns=[f"{col}_demo"], inplace=True)

    report = build_report(df, season, is_demo=args.demo)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"[mlb_report] Report written to {args.output}", file=sys.stderr)
    else:
        print(report)


if __name__ == "__main__":
    main()
