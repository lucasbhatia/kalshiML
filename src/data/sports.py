"""Sports data pipeline — NBA, MLB, NHL team ratings and win probabilities.

Uses free public APIs:
- NBA: nba_api package (stats.nba.com)
- MLB: statsapi.mlb.com (no key needed)
- NHL: api-web.nhle.com (no key needed)

Computes P(team wins) using:
- NBA: Logistic model on net rating differential + home court advantage
- MLB: Log5 method on Pythagorean win% + pitcher ERA adjustment
- NHL: Logistic model on goal differential + home ice advantage
"""

import math
import re
from datetime import datetime, timezone
from typing import Optional

import requests

from src.utils.db import get_db
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.sports")


# ─── NBA ───────────────────────────────────────────────────────

class NBAPredictor:
    """NBA win probability model using team net ratings."""

    HOME_COURT_ADV = 3.0  # ~3 points HCA in NBA

    def __init__(self):
        self.team_ratings: dict[int, dict] = {}
        self.team_names: dict[int, str] = {}
        self.team_abbrevs: dict[str, int] = {}
        self._loaded = False

    def load_ratings(self) -> bool:
        """Fetch current season team ratings from NBA stats API."""
        try:
            from nba_api.stats.endpoints import teamestimatedmetrics, leaguestandings
            from nba_api.stats.static import teams as nba_teams
            import time

            # Map team IDs to names/abbreviations
            all_teams = nba_teams.get_teams()
            for t in all_teams:
                self.team_names[t["id"]] = t["full_name"]
                self.team_abbrevs[t["abbreviation"]] = t["id"]

            # Get estimated metrics (net rating, offensive/defensive rating)
            time.sleep(1)  # Rate limit
            metrics = teamestimatedmetrics.TeamEstimatedMetrics(season="2025-26")
            df = metrics.get_data_frames()[0]

            for _, row in df.iterrows():
                tid = row["TEAM_ID"]
                self.team_ratings[tid] = {
                    "net_rating": row.get("E_NET_RATING", 0),
                    "off_rating": row.get("E_OFF_RATING", 0),
                    "def_rating": row.get("E_DEF_RATING", 0),
                    "pace": row.get("E_PACE", 0),
                    "win_pct": row.get("W_PCT", 0.5),
                }

            self._loaded = True
            logger.info(f"Loaded NBA ratings for {len(self.team_ratings)} teams")
            return True

        except Exception as e:
            logger.error(f"Failed to load NBA ratings: {e}")
            return False

    def get_todays_games(self) -> list[dict]:
        """Get today's NBA games with teams."""
        try:
            from nba_api.stats.endpoints import scoreboardv2
            import time

            today = datetime.now().strftime("%Y-%m-%d")
            time.sleep(1)
            sb = scoreboardv2.ScoreboardV2(game_date=today)
            games_df = sb.get_data_frames()[0]

            games = []
            for _, row in games_df.iterrows():
                home_id = row["HOME_TEAM_ID"]
                away_id = row["VISITOR_TEAM_ID"]
                games.append({
                    "home_team_id": home_id,
                    "away_team_id": away_id,
                    "home_team": self.team_names.get(home_id, str(home_id)),
                    "away_team": self.team_names.get(away_id, str(away_id)),
                    "game_id": row.get("GAME_ID"),
                })
            return games

        except Exception as e:
            logger.error(f"Failed to get NBA schedule: {e}")
            return []

    def win_probability(self, home_team_id: int, away_team_id: int) -> float:
        """P(home team wins) using net rating differential."""
        if not self._loaded:
            return 0.5

        home = self.team_ratings.get(home_team_id, {})
        away = self.team_ratings.get(away_team_id, {})

        home_net = home.get("net_rating", 0)
        away_net = away.get("net_rating", 0)

        # Logistic model: diff in net rating + HCA, ~10-point scale
        diff = home_net - away_net + self.HOME_COURT_ADV
        return 1.0 / (1.0 + 10 ** (-diff / 10.0))

    def score_kalshi_markets(self, markets: list[dict]) -> list[dict]:
        """Score NBA game markets against model probabilities."""
        if not self._loaded:
            self.load_ratings()

        games = self.get_todays_games()
        scored = []

        for market in markets:
            if market.get("series") != "KXNBAGAME":
                continue

            ticker = market.get("ticker", "")
            title = market.get("title", "")

            # Match market to game
            matched_game = None
            for game in games:
                home_short = game["home_team"].split()[-1].lower()
                away_short = game["away_team"].split()[-1].lower()
                if home_short in title.lower() or away_short in title.lower():
                    matched_game = game
                    break

            if not matched_game:
                continue

            # Determine which team this market is for
            model_home_prob = self.win_probability(
                matched_game["home_team_id"],
                matched_game["away_team_id"],
            )

            # Is this market for the home team or away team?
            home_name = matched_game["home_team"].split()[-1].lower()
            # Check if the ticker ends with the team abbreviation
            is_home_team = home_name in title.lower() and "Winner" in title

            if is_home_team:
                model_prob = model_home_prob
            else:
                model_prob = 1.0 - model_home_prob

            yes_bid = market.get("yes_bid", 0)
            no_bid = market.get("no_bid", 0)
            yes_edge = model_prob - yes_bid if yes_bid > 0 else 0
            no_edge = (1.0 - model_prob) - no_bid if no_bid > 0 else 0

            scored.append({
                **market,
                "model_prob": model_prob,
                "model_source": "nba_net_rating",
                "home_team": matched_game["home_team"],
                "away_team": matched_game["away_team"],
                "yes_edge": yes_edge,
                "no_edge": no_edge,
                "best_side": "yes" if yes_edge > no_edge else "no",
                "best_edge": max(yes_edge, no_edge),
            })

        scored.sort(key=lambda x: x["best_edge"], reverse=True)
        return scored


# ─── MLB ───────────────────────────────────────────────────────

class MLBPredictor:
    """MLB win probability using Pythagorean expectation + Log5."""

    HOME_FIELD_ADV = 1.04  # ~54% home win rate in MLB

    def __init__(self):
        self.team_stats: dict[str, dict] = {}
        self._loaded = False

    def load_ratings(self) -> bool:
        """Fetch current standings and compute Pythagorean win%."""
        try:
            resp = requests.get(
                "https://statsapi.mlb.com/api/v1/standings",
                params={"leagueId": "103,104", "season": "2026"},
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()

            for division in data.get("records", []):
                for team in division.get("teamRecords", []):
                    name = team["team"]["name"]
                    tid = team["team"]["id"]
                    rs = team.get("runsScored", 0)
                    ra = team.get("runsAllowed", 0)
                    w = team.get("wins", 0)
                    l = team.get("losses", 0)

                    pyth = self._pythagorean(rs, ra)

                    self.team_stats[name] = {
                        "id": tid,
                        "runs_scored": rs,
                        "runs_allowed": ra,
                        "wins": w,
                        "losses": l,
                        "pyth_pct": pyth,
                        "actual_pct": w / (w + l) if (w + l) > 0 else 0.5,
                    }

            self._loaded = True
            logger.info(f"Loaded MLB ratings for {len(self.team_stats)} teams")
            return True

        except Exception as e:
            logger.error(f"Failed to load MLB ratings: {e}")
            return False

    def get_todays_games(self) -> list[dict]:
        """Get today's MLB games with probable pitchers."""
        try:
            today = datetime.now().strftime("%Y-%m-%d")
            resp = requests.get(
                "https://statsapi.mlb.com/api/v1/schedule",
                params={
                    "date": today,
                    "sportId": 1,
                    "hydrate": "probablePitcher,team",
                },
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()

            games = []
            for date_entry in data.get("dates", []):
                for game in date_entry.get("games", []):
                    away = game["teams"]["away"]
                    home = game["teams"]["home"]

                    games.append({
                        "home_team": home["team"]["name"],
                        "away_team": away["team"]["name"],
                        "home_pitcher": away.get("probablePitcher", {}).get("fullName"),
                        "away_pitcher": home.get("probablePitcher", {}).get("fullName"),
                        "game_id": game.get("gamePk"),
                    })

            return games

        except Exception as e:
            logger.error(f"Failed to get MLB schedule: {e}")
            return []

    def win_probability(self, home_team: str, away_team: str) -> float:
        """P(home team wins) using Log5 method on Pythagorean win%."""
        if not self._loaded:
            return 0.5

        home = self.team_stats.get(home_team, {})
        away = self.team_stats.get(away_team, {})

        pa = home.get("pyth_pct", 0.5)
        pb = away.get("pyth_pct", 0.5)

        # Log5: P(A beats B)
        denom = pa + pb - 2 * pa * pb
        if abs(denom) < 0.001:
            p_home = 0.5
        else:
            p_home = (pa - pa * pb) / denom

        # Apply home field advantage
        p_home = min(0.95, p_home * self.HOME_FIELD_ADV)
        return p_home

    def _pythagorean(self, rs: int, ra: int, exp: float = 1.83) -> float:
        """Pythagorean win% for baseball."""
        if rs + ra == 0:
            return 0.5
        return rs ** exp / (rs ** exp + ra ** exp)

    def score_kalshi_markets(self, markets: list[dict]) -> list[dict]:
        """Score MLB game markets."""
        if not self._loaded:
            self.load_ratings()

        scored = []
        for market in markets:
            if market.get("series") != "KXMLBGAME":
                continue

            title = market.get("title", "")
            yes_bid = market.get("yes_bid", 0)
            no_bid = market.get("no_bid", 0)

            # Try to match team names from title
            for home_name, home_stats in self.team_stats.items():
                short_home = home_name.split()[-1].lower()
                if short_home not in title.lower():
                    continue

                for away_name, away_stats in self.team_stats.items():
                    if away_name == home_name:
                        continue
                    short_away = away_name.split()[-1].lower()
                    if short_away not in title.lower():
                        continue

                    model_prob = self.win_probability(home_name, away_name)

                    # Determine which team the market references
                    # Title format: "Team A vs Team B Winner?" with the YES team first
                    if title.lower().index(short_home) < title.lower().index(short_away):
                        this_team_prob = model_prob
                    else:
                        this_team_prob = 1.0 - model_prob

                    yes_edge = this_team_prob - yes_bid if yes_bid > 0 else 0
                    no_edge = (1.0 - this_team_prob) - no_bid if no_bid > 0 else 0

                    scored.append({
                        **market,
                        "model_prob": this_team_prob,
                        "model_source": "mlb_pythagorean_log5",
                        "home_team": home_name,
                        "away_team": away_name,
                        "yes_edge": yes_edge,
                        "no_edge": no_edge,
                        "best_side": "yes" if yes_edge > no_edge else "no",
                        "best_edge": max(yes_edge, no_edge),
                    })
                    break
                break

        scored.sort(key=lambda x: x["best_edge"], reverse=True)
        return scored


# ─── NHL ───────────────────────────────────────────────────────

class NHLPredictor:
    """NHL win probability using goal differential."""

    HOME_ICE_ADV = 0.08  # ~54% home win in NHL

    def __init__(self):
        self.team_stats: dict[str, dict] = {}
        self._loaded = False

    def load_ratings(self) -> bool:
        """Fetch standings and compute team ratings."""
        try:
            today = datetime.now().strftime("%Y-%m-%d")
            resp = requests.get(
                f"https://api-web.nhle.com/v1/standings/{today}",
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()

            for team in data.get("standings", []):
                abbrev = team["teamAbbrev"]["default"]
                name = team["teamName"]["default"]
                gp = team.get("gamesPlayed", 1)
                gf = team.get("goalFor", 0)
                ga = team.get("goalAgainst", 0)

                self.team_stats[abbrev] = {
                    "name": name,
                    "gf_per_game": gf / max(gp, 1),
                    "ga_per_game": ga / max(gp, 1),
                    "points_pct": team.get("pointPctg", 0.5),
                    "wins": team.get("wins", 0),
                    "losses": team.get("losses", 0),
                    "ot_losses": team.get("otLosses", 0),
                }

            self._loaded = True
            logger.info(f"Loaded NHL ratings for {len(self.team_stats)} teams")
            return True

        except Exception as e:
            logger.error(f"Failed to load NHL ratings: {e}")
            return False

    def win_probability(self, home_abbrev: str, away_abbrev: str) -> float:
        """P(home wins in regulation + OT) using goal differential."""
        if not self._loaded:
            return 0.5

        home = self.team_stats.get(home_abbrev, {})
        away = self.team_stats.get(away_abbrev, {})

        home_exp = (home.get("gf_per_game", 2.8) + away.get("ga_per_game", 2.8)) / 2
        away_exp = (away.get("gf_per_game", 2.8) + home.get("ga_per_game", 2.8)) / 2

        # Apply home ice
        home_exp *= (1 + self.HOME_ICE_ADV)
        away_exp *= (1 - self.HOME_ICE_ADV)

        diff = home_exp - away_exp
        return 1.0 / (1.0 + math.exp(-1.5 * diff))

    def score_kalshi_markets(self, markets: list[dict]) -> list[dict]:
        """Score NHL game markets."""
        if not self._loaded:
            self.load_ratings()

        scored = []
        for market in markets:
            if market.get("series") != "KXNHLGAME":
                continue

            title = market.get("title", "")
            yes_bid = market.get("yes_bid", 0)
            no_bid = market.get("no_bid", 0)

            # Match teams by abbreviation or city name
            for abbrev, stats in self.team_stats.items():
                team_name = stats["name"].lower()
                if team_name not in title.lower() and abbrev.lower() not in title.lower():
                    continue

                # This team is referenced — compute probability
                # We need to find the opponent too
                for opp_abbrev, opp_stats in self.team_stats.items():
                    if opp_abbrev == abbrev:
                        continue
                    opp_name = opp_stats["name"].lower()
                    if opp_name not in title.lower():
                        continue

                    # Assume first team mentioned in title is home
                    idx_team = title.lower().find(team_name)
                    idx_opp = title.lower().find(opp_name)

                    if idx_team < idx_opp:
                        model_prob = self.win_probability(abbrev, opp_abbrev)
                    else:
                        model_prob = 1.0 - self.win_probability(opp_abbrev, abbrev)

                    yes_edge = model_prob - yes_bid if yes_bid > 0 else 0
                    no_edge = (1.0 - model_prob) - no_bid if no_bid > 0 else 0

                    scored.append({
                        **market,
                        "model_prob": model_prob,
                        "model_source": "nhl_goal_diff",
                        "yes_edge": yes_edge,
                        "no_edge": no_edge,
                        "best_side": "yes" if yes_edge > no_edge else "no",
                        "best_edge": max(yes_edge, no_edge),
                    })
                    break
                break

        scored.sort(key=lambda x: x["best_edge"], reverse=True)
        return scored


# ─── Unified interface ─────────────────────────────────────────

class SportsPredictor:
    """Unified sports prediction combining NBA, MLB, NHL models."""

    def __init__(self):
        self.nba = NBAPredictor()
        self.mlb = MLBPredictor()
        self.nhl = NHLPredictor()

    def load_all(self) -> dict:
        """Load all sports ratings. Returns status dict."""
        results = {}
        results["nba"] = self.nba.load_ratings()
        results["mlb"] = self.mlb.load_ratings()
        results["nhl"] = self.nhl.load_ratings()
        return results

    def score_all_markets(self, markets: list[dict]) -> list[dict]:
        """Score all sports game markets across NBA, MLB, NHL."""
        all_scored = []
        all_scored.extend(self.nba.score_kalshi_markets(markets))
        all_scored.extend(self.mlb.score_kalshi_markets(markets))
        all_scored.extend(self.nhl.score_kalshi_markets(markets))
        all_scored.sort(key=lambda x: x["best_edge"], reverse=True)
        return all_scored
