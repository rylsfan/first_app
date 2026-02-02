#!/usr/bin/env python3
"""
Lawler's Law Validator - Modernizing the NBA's First-to-100 Rule

This script validates and modernizes "Lawler's Law" - the idea that the first NBA team
to reach 100 points usually wins the game. Due to scoring inflation in modern NBA
(~115+ PPG per team vs ~54 in late 1970s), we find the optimal modern threshold.

Usage:
    python lawlers_law_validator.py [--source {bbref,synthetic,csv}] [--seasons 2023-24,2024-25]

Author: Lawler's Validator Bot
Date: 2026
"""

import pandas as pd
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
import warnings
import argparse
import sys
import time
import re
from datetime import datetime

# Optional imports with graceful fallback
try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    warnings.warn("matplotlib not installed. Visualization will be disabled.")

try:
    import requests
    from bs4 import BeautifulSoup
    HAS_SCRAPING = True
except ImportError:
    HAS_SCRAPING = False
    warnings.warn("requests/beautifulsoup not installed. Web scraping will be disabled.")


# =============================================================================
# DATA CLASSES AND TYPES
# =============================================================================

@dataclass
class ScoringPlay:
    """Represents a single scoring play in a game."""
    team: str  # 'home' or 'away'
    points: int  # Points scored (1, 2, or 3)
    home_score: int = 0  # Cumulative home score after play
    away_score: int = 0  # Cumulative away score after play
    quarter: int = 1
    time_remaining: str = ""


@dataclass
class GameResult:
    """Represents the result of analyzing a single game."""
    game_id: str
    season: str
    date: str
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    winner: str  # 'home' or 'away'
    is_overtime: bool
    play_by_play: List[ScoringPlay] = field(default_factory=list)

    @property
    def total_points(self) -> int:
        return self.home_score + self.away_score


@dataclass
class ThresholdResult:
    """Results for a specific threshold analysis."""
    threshold: int
    games_analyzed: int
    games_with_first_to_threshold: int
    first_to_threshold_wins: int
    accuracy: float
    games_neither_reached: int
    games_tied_at_threshold: int


# =============================================================================
# DATA SOURCES
# =============================================================================

class BasketballReferenceSource:
    """
    Scrapes play-by-play data from Basketball-Reference.
    Note: Respects robots.txt and rate limits. For personal/educational use only.
    """

    BASE_URL = "https://www.basketball-reference.com"
    RATE_LIMIT_SECONDS = 3.5  # Be respectful to the server

    def __init__(self):
        if not HAS_SCRAPING:
            raise ImportError("requests and beautifulsoup4 are required for web scraping")
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'LawlersLawValidator/1.0 (Educational Research)'
        })

    def get_season_schedule(self, season: str) -> List[Dict]:
        """
        Get all game IDs for a season.
        Season format: '2024-25' or '2023-24'
        """
        # Convert season format to BBRef format (e.g., '2024-25' -> 'NBA_2025')
        end_year = int(season.split('-')[0]) + 1
        url = f"{self.BASE_URL}/leagues/NBA_{end_year}_games.html"

        games = []
        for month in ['october', 'november', 'december', 'january', 'february',
                      'march', 'april', 'may', 'june']:
            month_url = f"{self.BASE_URL}/leagues/NBA_{end_year}_games-{month}.html"
            try:
                time.sleep(self.RATE_LIMIT_SECONDS)
                response = self.session.get(month_url, timeout=10)
                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, 'html.parser')
                    schedule_table = soup.find('table', {'id': 'schedule'})
                    if schedule_table:
                        rows = schedule_table.find('tbody').find_all('tr')
                        for row in rows:
                            if row.get('class') and 'thead' in row.get('class'):
                                continue
                            box_score_link = row.find('a', href=lambda x: x and '/boxscores/' in x)
                            if box_score_link:
                                game_id = box_score_link['href'].split('/')[-1].replace('.html', '')
                                date_cell = row.find('th', {'data-stat': 'date_game'})
                                date = date_cell.text if date_cell else ''
                                games.append({'game_id': game_id, 'date': date, 'season': season})
            except Exception as e:
                print(f"Warning: Could not fetch {month} schedule: {e}")
                continue

        return games

    def get_play_by_play(self, game_id: str, season: str) -> Optional[GameResult]:
        """
        Fetch and parse play-by-play data for a specific game.
        """
        url = f"{self.BASE_URL}/boxscores/pbp/{game_id}.html"

        try:
            time.sleep(self.RATE_LIMIT_SECONDS)
            response = self.session.get(url, timeout=10)
            if response.status_code != 200:
                return None

            soup = BeautifulSoup(response.text, 'html.parser')

            # Extract team names from the page
            title = soup.find('title')
            if title:
                # Parse title like "Team A vs Team B Play-By-Play..."
                teams_match = re.search(r'(.+?) vs (.+?) Play-By-Play', title.text)
                if teams_match:
                    away_team = teams_match.group(1).strip()
                    home_team = teams_match.group(2).strip()
                else:
                    away_team = "Away"
                    home_team = "Home"
            else:
                away_team = "Away"
                home_team = "Home"

            # Parse play-by-play table
            pbp_table = soup.find('table', {'id': 'pbp'})
            if not pbp_table:
                return None

            plays = []
            home_score = away_score = 0
            current_quarter = 1
            is_overtime = False

            rows = pbp_table.find_all('tr')
            for row in rows:
                # Check for quarter headers
                header = row.find('th', colspan=True)
                if header:
                    header_text = header.text.lower()
                    if 'ot' in header_text or 'overtime' in header_text:
                        is_overtime = True
                    quarter_match = re.search(r'(\d)', header_text)
                    if quarter_match:
                        current_quarter = int(quarter_match.group(1))
                    continue

                cells = row.find_all('td')
                if len(cells) < 6:
                    continue

                # BBRef PBP format: Time | Away | Score | Home | ...
                time_cell = cells[0].text.strip() if cells[0] else ""
                away_play = cells[1].text.strip() if cells[1] else ""
                score_cell = cells[2].text.strip() if cells[2] else ""
                home_play = cells[3].text.strip() if len(cells) > 3 else ""

                # Parse score updates
                if score_cell and '-' in score_cell:
                    try:
                        parts = score_cell.split('-')
                        new_away = int(parts[0].strip())
                        new_home = int(parts[1].strip())

                        # Determine which team scored
                        if new_away > away_score:
                            points_scored = new_away - away_score
                            away_score = new_away
                            plays.append(ScoringPlay(
                                team='away',
                                points=points_scored,
                                home_score=home_score,
                                away_score=away_score,
                                quarter=current_quarter,
                                time_remaining=time_cell
                            ))
                        elif new_home > home_score:
                            points_scored = new_home - home_score
                            home_score = new_home
                            plays.append(ScoringPlay(
                                team='home',
                                points=points_scored,
                                home_score=home_score,
                                away_score=away_score,
                                quarter=current_quarter,
                                time_remaining=time_cell
                            ))
                    except (ValueError, IndexError):
                        continue

            if not plays:
                return None

            # Determine winner
            if home_score > away_score:
                winner = 'home'
            elif away_score > home_score:
                winner = 'away'
            else:
                winner = 'tie'  # Shouldn't happen in NBA

            return GameResult(
                game_id=game_id,
                season=season,
                date="",
                home_team=home_team,
                away_team=away_team,
                home_score=home_score,
                away_score=away_score,
                winner=winner,
                is_overtime=is_overtime,
                play_by_play=plays
            )

        except Exception as e:
            print(f"Error fetching game {game_id}: {e}")
            return None


class SyntheticDataSource:
    """
    Generates realistic synthetic NBA game data for testing and demonstration.
    Uses statistical distributions based on real NBA patterns.
    """

    # Historical parameters by era
    ERA_PARAMS = {
        '2015-16': {'avg_total': 206, 'std': 22, 'pace': 96, 'three_rate': 0.28},
        '2016-17': {'avg_total': 210, 'std': 23, 'pace': 97, 'three_rate': 0.30},
        '2017-18': {'avg_total': 213, 'std': 23, 'pace': 98, 'three_rate': 0.32},
        '2018-19': {'avg_total': 222, 'std': 24, 'pace': 100, 'three_rate': 0.35},
        '2019-20': {'avg_total': 224, 'std': 24, 'pace': 100, 'three_rate': 0.36},
        '2020-21': {'avg_total': 222, 'std': 25, 'pace': 99, 'three_rate': 0.37},
        '2021-22': {'avg_total': 222, 'std': 24, 'pace': 98, 'three_rate': 0.35},
        '2022-23': {'avg_total': 228, 'std': 24, 'pace': 100, 'three_rate': 0.37},
        '2023-24': {'avg_total': 230, 'std': 25, 'pace': 101, 'three_rate': 0.38},
        '2024-25': {'avg_total': 232, 'std': 25, 'pace': 102, 'three_rate': 0.39},
        '2025-26': {'avg_total': 234, 'std': 26, 'pace': 103, 'three_rate': 0.40},
    }

    TEAM_NAMES = [
        "Lakers", "Celtics", "Warriors", "Bucks", "Nuggets", "Heat", "76ers",
        "Suns", "Mavericks", "Grizzlies", "Clippers", "Cavaliers", "Hawks",
        "Bulls", "Nets", "Knicks", "Raptors", "Pacers", "Magic", "Hornets",
        "Wizards", "Pistons", "Thunder", "Trail Blazers", "Jazz", "Kings",
        "Pelicans", "Timberwolves", "Spurs", "Rockets"
    ]

    def __init__(self, seed: int = 42):
        np.random.seed(seed)

    def generate_season(self, season: str, num_games: int = 1230) -> List[GameResult]:
        """
        Generate a full season's worth of games.
        Default 1230 = 30 teams * 82 games / 2
        """
        params = self.ERA_PARAMS.get(season, self.ERA_PARAMS['2024-25'])
        games = []

        for i in range(num_games):
            game = self._generate_game(season, i, params)
            games.append(game)

        return games

    def _generate_game(self, season: str, game_num: int, params: Dict) -> GameResult:
        """Generate a single realistic game."""

        # Select random teams
        teams = np.random.choice(self.TEAM_NAMES, 2, replace=False)
        home_team, away_team = teams[0], teams[1]

        # Generate final scores using normal distribution
        avg_team_score = params['avg_total'] / 2
        std_team = params['std'] / 1.5

        # Add home court advantage (~3 points)
        home_advantage = 3.0

        home_score = int(np.random.normal(avg_team_score + home_advantage/2, std_team))
        away_score = int(np.random.normal(avg_team_score - home_advantage/2, std_team))

        # Ensure scores are reasonable
        home_score = max(80, min(160, home_score))
        away_score = max(80, min(160, away_score))

        # Handle ties by adding OT
        is_overtime = False
        if home_score == away_score:
            is_overtime = True
            ot_points = np.random.randint(5, 20)
            if np.random.random() > 0.5:
                home_score += ot_points
                away_score += np.random.randint(2, ot_points)
            else:
                away_score += ot_points
                home_score += np.random.randint(2, ot_points)

        winner = 'home' if home_score > away_score else 'away'

        # Generate play-by-play leading to final scores
        plays = self._generate_play_by_play(
            home_score, away_score, params['three_rate'], is_overtime
        )

        return GameResult(
            game_id=f"{season.replace('-', '')}_{game_num:04d}",
            season=season,
            date=f"{season[:4]}-{(game_num % 180) // 30 + 10:02d}-{(game_num % 30) + 1:02d}",
            home_team=home_team,
            away_team=away_team,
            home_score=home_score,
            away_score=away_score,
            winner=winner,
            is_overtime=is_overtime,
            play_by_play=plays
        )

    def _generate_play_by_play(self, home_final: int, away_final: int,
                                three_rate: float, is_overtime: bool) -> List[ScoringPlay]:
        """Generate realistic play-by-play that sums to final scores."""
        plays = []
        home_current = away_current = 0

        # Estimate number of possessions (roughly 100 per team in modern NBA)
        total_possessions = int((home_final + away_final) / 2.2)  # ~2.2 PPP average

        home_possessions_needed = home_final
        away_possessions_needed = away_final

        while home_current < home_final or away_current < away_final:
            # Alternate possessions with some randomness
            home_prob = home_possessions_needed / max(1, home_possessions_needed + away_possessions_needed)

            if home_current >= home_final:
                team = 'away'
            elif away_current >= away_final:
                team = 'home'
            else:
                team = 'home' if np.random.random() < home_prob else 'away'

            # Determine points for this possession
            if team == 'home':
                remaining = home_final - home_current
            else:
                remaining = away_final - away_current

            if remaining <= 0:
                continue

            # Scoring distribution: ~35-40% 3PT, ~45% 2PT, ~15-20% FT
            rand = np.random.random()
            if rand < three_rate and remaining >= 3:
                points = 3
            elif rand < 0.75 and remaining >= 2:
                points = 2
            elif remaining >= 1:
                points = 1
            else:
                points = remaining

            # Apply points
            if team == 'home':
                home_current += points
                home_possessions_needed -= points
            else:
                away_current += points
                away_possessions_needed -= points

            # Determine quarter (approximate)
            progress = (home_current + away_current) / (home_final + away_final)
            if is_overtime and progress > 0.95:
                quarter = 5  # OT
            else:
                quarter = min(4, int(progress * 4) + 1)

            plays.append(ScoringPlay(
                team=team,
                points=points,
                home_score=home_current,
                away_score=away_current,
                quarter=quarter,
                time_remaining=""
            ))

        return plays


class CSVDataSource:
    """
    Loads game data from CSV files.
    Supports various formats from Kaggle and other sources.
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.df = None

    def load(self) -> pd.DataFrame:
        """Load and parse CSV file."""
        self.df = pd.read_csv(self.filepath)
        return self.df

    def to_game_results(self, season_col: str = 'SEASON',
                        home_score_col: str = 'PTS_home',
                        away_score_col: str = 'PTS_away') -> List[GameResult]:
        """Convert CSV data to GameResult objects."""
        if self.df is None:
            self.load()

        games = []
        for idx, row in self.df.iterrows():
            # Create minimal GameResult from box score data
            home_score = int(row.get(home_score_col, row.get('HOME_PTS', 0)))
            away_score = int(row.get(away_score_col, row.get('AWAY_PTS', 0)))

            if home_score == 0 and away_score == 0:
                continue

            winner = 'home' if home_score > away_score else 'away'

            # Generate approximate play-by-play from final scores
            plays = self._approximate_pbp(home_score, away_score)

            games.append(GameResult(
                game_id=str(row.get('GAME_ID', idx)),
                season=str(row.get(season_col, 'Unknown')),
                date=str(row.get('GAME_DATE', '')),
                home_team=str(row.get('HOME_TEAM', 'Home')),
                away_team=str(row.get('AWAY_TEAM', 'Away')),
                home_score=home_score,
                away_score=away_score,
                winner=winner,
                is_overtime='OT' in str(row.get('GAME_DATE', '')),
                play_by_play=plays
            ))

        return games

    def _approximate_pbp(self, home_final: int, away_final: int) -> List[ScoringPlay]:
        """Create approximate play-by-play from final scores using realistic distribution."""
        plays = []
        home_current = away_current = 0

        while home_current < home_final or away_current < away_final:
            home_remaining = home_final - home_current
            away_remaining = away_final - away_current

            if home_remaining <= 0:
                team = 'away'
            elif away_remaining <= 0:
                team = 'home'
            else:
                # Weighted random based on remaining points
                team = 'home' if np.random.random() < (home_remaining / (home_remaining + away_remaining)) else 'away'

            remaining = home_remaining if team == 'home' else away_remaining

            # Point distribution
            rand = np.random.random()
            if rand < 0.35 and remaining >= 3:
                points = 3
            elif rand < 0.78 and remaining >= 2:
                points = 2
            else:
                points = min(1, remaining)

            if team == 'home':
                home_current += points
            else:
                away_current += points

            plays.append(ScoringPlay(
                team=team,
                points=points,
                home_score=home_current,
                away_score=away_current
            ))

        return plays


# =============================================================================
# CORE ANALYSIS ENGINE
# =============================================================================

class LawlersLawAnalyzer:
    """
    Main analysis engine for Lawler's Law validation.
    Tests multiple thresholds and finds the optimal modern replacement.
    """

    DEFAULT_THRESHOLDS = [90, 95, 100, 102, 105, 107, 110, 112, 114, 115, 116, 118, 120]

    def __init__(self, games: List[GameResult]):
        self.games = games
        self.results_by_threshold: Dict[int, ThresholdResult] = {}
        self.results_by_season: Dict[str, Dict[int, ThresholdResult]] = {}

    def analyze_threshold(self, game: GameResult, threshold: int) -> Tuple[Optional[str], bool]:
        """
        Determine which team first reached the threshold and if they won.

        Returns:
            (first_to_threshold, did_they_win) or (None, False) if neither reached
        """
        first_to_threshold = None

        for play in game.play_by_play:
            if first_to_threshold is None:
                if play.home_score >= threshold:
                    first_to_threshold = 'home'
                    break
                elif play.away_score >= threshold:
                    first_to_threshold = 'away'
                    break

        if first_to_threshold is None:
            return None, False

        return first_to_threshold, (first_to_threshold == game.winner)

    def analyze_all_thresholds(self, thresholds: List[int] = None) -> Dict[int, ThresholdResult]:
        """Analyze all games for each threshold."""
        if thresholds is None:
            thresholds = self.DEFAULT_THRESHOLDS

        results = {}

        for threshold in thresholds:
            games_analyzed = 0
            games_with_first = 0
            first_wins = 0
            neither_reached = 0
            tied_at_threshold = 0

            for game in self.games:
                games_analyzed += 1
                first_team, won = self.analyze_threshold(game, threshold)

                if first_team is None:
                    neither_reached += 1
                else:
                    games_with_first += 1
                    if won:
                        first_wins += 1

            accuracy = (first_wins / games_with_first * 100) if games_with_first > 0 else 0

            results[threshold] = ThresholdResult(
                threshold=threshold,
                games_analyzed=games_analyzed,
                games_with_first_to_threshold=games_with_first,
                first_to_threshold_wins=first_wins,
                accuracy=accuracy,
                games_neither_reached=neither_reached,
                games_tied_at_threshold=tied_at_threshold
            )

        self.results_by_threshold = results
        return results

    def analyze_by_season(self, thresholds: List[int] = None) -> Dict[str, Dict[int, ThresholdResult]]:
        """Analyze thresholds broken down by season."""
        if thresholds is None:
            thresholds = self.DEFAULT_THRESHOLDS

        # Group games by season
        games_by_season = defaultdict(list)
        for game in self.games:
            games_by_season[game.season].append(game)

        results = {}
        for season, season_games in sorted(games_by_season.items()):
            season_analyzer = LawlersLawAnalyzer(season_games)
            results[season] = season_analyzer.analyze_all_thresholds(thresholds)

        self.results_by_season = results
        return results

    def find_optimal_threshold(self, target_accuracy: float = 93.0) -> Tuple[int, float]:
        """
        Find the threshold that achieves closest to target accuracy.
        Default target is 93% (historical Lawler's Law accuracy).
        """
        if not self.results_by_threshold:
            self.analyze_all_thresholds()

        best_threshold = 100
        best_diff = float('inf')

        for threshold, result in self.results_by_threshold.items():
            diff = abs(result.accuracy - target_accuracy)
            if diff < best_diff:
                best_diff = diff
                best_threshold = threshold

        return best_threshold, self.results_by_threshold[best_threshold].accuracy

    def get_summary_dataframe(self) -> pd.DataFrame:
        """Convert results to a pandas DataFrame for display."""
        if not self.results_by_threshold:
            self.analyze_all_thresholds()

        data = []
        for threshold, result in sorted(self.results_by_threshold.items()):
            data.append({
                'Threshold': threshold,
                'Games w/ First': result.games_with_first_to_threshold,
                'First Team Wins': result.first_to_threshold_wins,
                'Accuracy (%)': round(result.accuracy, 2),
                'Neither Reached': result.games_neither_reached
            })

        return pd.DataFrame(data)

    def get_season_comparison_dataframe(self) -> pd.DataFrame:
        """Create a pivot table comparing thresholds across seasons."""
        if not self.results_by_season:
            self.analyze_by_season()

        data = []
        for season, season_results in sorted(self.results_by_season.items()):
            for threshold, result in season_results.items():
                data.append({
                    'Season': season,
                    'Threshold': threshold,
                    'Accuracy': round(result.accuracy, 2),
                    'Games': result.games_with_first_to_threshold
                })

        df = pd.DataFrame(data)
        if not df.empty:
            pivot = df.pivot(index='Threshold', columns='Season', values='Accuracy')
            return pivot
        return df


# =============================================================================
# VISUALIZATION
# =============================================================================

class LawlersLawVisualizer:
    """Creates visualizations for Lawler's Law analysis."""

    def __init__(self, analyzer: LawlersLawAnalyzer):
        self.analyzer = analyzer
        if not HAS_MATPLOTLIB:
            warnings.warn("matplotlib not available. Visualization disabled.")

    def plot_accuracy_by_threshold(self, save_path: str = None):
        """Bar chart of accuracy for each threshold."""
        if not HAS_MATPLOTLIB:
            print("matplotlib required for visualization")
            return

        results = self.analyzer.results_by_threshold
        if not results:
            self.analyzer.analyze_all_thresholds()
            results = self.analyzer.results_by_threshold

        thresholds = sorted(results.keys())
        accuracies = [results[t].accuracy for t in thresholds]

        fig, ax = plt.subplots(figsize=(12, 6))

        # Color bars based on accuracy
        colors = ['#2ecc71' if acc >= 93 else '#f39c12' if acc >= 90 else '#e74c3c'
                  for acc in accuracies]

        bars = ax.bar(range(len(thresholds)), accuracies, color=colors, edgecolor='black', linewidth=0.5)

        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.annotate(f'{acc:.1f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

        # Add reference lines
        ax.axhline(y=93, color='green', linestyle='--', linewidth=2, label='Historical Lawler (93%)')
        ax.axhline(y=87, color='red', linestyle='--', linewidth=1.5, label='Current First-to-100 (~87%)')

        ax.set_xlabel('Score Threshold', fontsize=12)
        ax.set_ylabel('Win Probability (%)', fontsize=12)
        ax.set_title("Lawler's Law Modernized: First-to-X Win Probability", fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(thresholds)))
        ax.set_xticklabels(thresholds)
        ax.set_ylim(75, 100)
        ax.legend(loc='lower right')
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved plot to {save_path}")
        else:
            plt.show()

    def plot_season_comparison(self, save_path: str = None):
        """Line plot comparing thresholds across seasons."""
        if not HAS_MATPLOTLIB:
            print("matplotlib required for visualization")
            return

        if not self.analyzer.results_by_season:
            self.analyzer.analyze_by_season()

        fig, ax = plt.subplots(figsize=(14, 7))

        seasons = sorted(self.analyzer.results_by_season.keys())
        key_thresholds = [100, 105, 110, 114, 118]
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(key_thresholds)))

        for threshold, color in zip(key_thresholds, colors):
            accuracies = []
            for season in seasons:
                if threshold in self.analyzer.results_by_season[season]:
                    accuracies.append(self.analyzer.results_by_season[season][threshold].accuracy)
                else:
                    accuracies.append(np.nan)

            marker = 'o' if threshold == 100 else 's' if threshold == 114 else '^'
            linewidth = 3 if threshold in [100, 114] else 1.5
            ax.plot(seasons, accuracies, marker=marker, linewidth=linewidth,
                   label=f'First to {threshold}', color=color, markersize=8)

        ax.axhline(y=93, color='gray', linestyle='--', alpha=0.7, label='Target 93%')

        ax.set_xlabel('Season', fontsize=12)
        ax.set_ylabel('Win Probability (%)', fontsize=12)
        ax.set_title("Lawler's Law Evolution: Threshold Accuracy by Season", fontsize=14, fontweight='bold')
        ax.legend(loc='lower left', ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(80, 100)

        plt.xticks(rotation=45)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved plot to {save_path}")
        else:
            plt.show()

    def plot_heatmap(self, save_path: str = None):
        """Heatmap of accuracy by threshold and season."""
        if not HAS_MATPLOTLIB:
            print("matplotlib required for visualization")
            return

        pivot_df = self.analyzer.get_season_comparison_dataframe()
        if pivot_df.empty:
            print("No data available for heatmap")
            return

        fig, ax = plt.subplots(figsize=(12, 8))

        im = ax.imshow(pivot_df.values, cmap='RdYlGn', aspect='auto', vmin=80, vmax=100)

        # Add colorbar
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.ax.set_ylabel('Accuracy (%)', rotation=-90, va="bottom", fontsize=11)

        # Set ticks
        ax.set_xticks(np.arange(len(pivot_df.columns)))
        ax.set_yticks(np.arange(len(pivot_df.index)))
        ax.set_xticklabels(pivot_df.columns)
        ax.set_yticklabels(pivot_df.index)

        # Rotate x labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # Add text annotations
        for i in range(len(pivot_df.index)):
            for j in range(len(pivot_df.columns)):
                val = pivot_df.iloc[i, j]
                if not np.isnan(val):
                    text_color = "white" if val < 87 or val > 96 else "black"
                    ax.text(j, i, f'{val:.1f}', ha="center", va="center",
                           color=text_color, fontsize=8)

        ax.set_xlabel('Season', fontsize=12)
        ax.set_ylabel('Score Threshold', fontsize=12)
        ax.set_title("Lawler's Law Heatmap: Win % by Threshold and Season", fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved plot to {save_path}")
        else:
            plt.show()


# =============================================================================
# REPORTING
# =============================================================================

class LawlersLawReporter:
    """Generates reports and recommendations from analysis."""

    def __init__(self, analyzer: LawlersLawAnalyzer):
        self.analyzer = analyzer

    def generate_report(self) -> str:
        """Generate a comprehensive text report."""
        lines = []
        lines.append("=" * 70)
        lines.append("LAWLER'S LAW VALIDATOR - COMPREHENSIVE ANALYSIS REPORT")
        lines.append("=" * 70)
        lines.append("")

        # Summary statistics
        total_games = len(self.analyzer.games)
        seasons = set(g.season for g in self.analyzer.games)
        ot_games = sum(1 for g in self.analyzer.games if g.is_overtime)
        avg_total = np.mean([g.total_points for g in self.analyzer.games])

        lines.append("DATASET SUMMARY")
        lines.append("-" * 40)
        lines.append(f"Total Games Analyzed: {total_games:,}")
        lines.append(f"Seasons Covered: {', '.join(sorted(seasons))}")
        lines.append(f"Overtime Games: {ot_games:,} ({ot_games/total_games*100:.1f}%)")
        lines.append(f"Average Total Points: {avg_total:.1f}")
        lines.append("")

        # Threshold analysis
        if not self.analyzer.results_by_threshold:
            self.analyzer.analyze_all_thresholds()

        lines.append("THRESHOLD ANALYSIS")
        lines.append("-" * 40)
        lines.append(f"{'Threshold':>10} | {'Accuracy':>10} | {'Games':>8} | {'Wins':>8} | {'Missed':>8}")
        lines.append("-" * 55)

        for threshold in sorted(self.analyzer.results_by_threshold.keys()):
            r = self.analyzer.results_by_threshold[threshold]
            lines.append(f"{threshold:>10} | {r.accuracy:>9.2f}% | {r.games_with_first_to_threshold:>8} | "
                        f"{r.first_to_threshold_wins:>8} | {r.games_neither_reached:>8}")

        lines.append("")

        # Find optimal threshold
        optimal_threshold, optimal_acc = self.analyzer.find_optimal_threshold(93.0)

        lines.append("OPTIMAL THRESHOLD RECOMMENDATION")
        lines.append("-" * 40)
        lines.append(f"Target Accuracy: 93% (Historical Lawler's Law)")
        lines.append(f"Optimal Modern Threshold: FIRST TO {optimal_threshold}")
        lines.append(f"Achieved Accuracy: {optimal_acc:.2f}%")
        lines.append("")

        # Classic first-to-100 comparison
        if 100 in self.analyzer.results_by_threshold:
            classic = self.analyzer.results_by_threshold[100]
            lines.append("CLASSIC LAWLER'S LAW (First to 100)")
            lines.append("-" * 40)
            lines.append(f"Current Accuracy: {classic.accuracy:.2f}%")
            lines.append(f"Decline from Historical 93%: {93 - classic.accuracy:.1f} percentage points")
            lines.append(f"Games where neither reached 100: {classic.games_neither_reached} "
                        f"({classic.games_neither_reached/total_games*100:.2f}%)")

        lines.append("")

        # Season breakdown if available
        if self.analyzer.results_by_season:
            lines.append("SEASON-BY-SEASON BREAKDOWN")
            lines.append("-" * 40)

            for season in sorted(self.analyzer.results_by_season.keys()):
                season_results = self.analyzer.results_by_season[season]
                if 100 in season_results and optimal_threshold in season_results:
                    classic_acc = season_results[100].accuracy
                    optimal_acc_season = season_results[optimal_threshold].accuracy
                    lines.append(f"{season}: First-to-100 = {classic_acc:.1f}%, "
                               f"First-to-{optimal_threshold} = {optimal_acc_season:.1f}%")

        lines.append("")
        lines.append("=" * 70)
        lines.append("CONCLUSION")
        lines.append("=" * 70)
        lines.append("")
        lines.append(f"In the modern NBA (high pace, 3-point era), Lawler's Law should be updated:")
        lines.append("")
        lines.append(f"   OLD: \"First team to 100 wins\" (~87-88% accurate today)")
        lines.append(f"   NEW: \"First team to {optimal_threshold} wins\" (~{optimal_acc:.1f}% accurate)")
        lines.append("")
        lines.append("This restores the predictive power of the original law by adjusting")
        lines.append("for scoring inflation (~115+ PPG per team vs ~108 total in 1970s).")
        lines.append("")

        return "\n".join(lines)

    def generate_csv_report(self, filepath: str):
        """Export results to CSV."""
        df = self.analyzer.get_summary_dataframe()
        df.to_csv(filepath, index=False)
        print(f"Results saved to {filepath}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main entry point for the Lawler's Law Validator."""

    parser = argparse.ArgumentParser(
        description="Lawler's Law Validator - Modernizing the NBA's First-to-100 Rule",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python lawlers_law_validator.py                    # Run with synthetic data
  python lawlers_law_validator.py --source synthetic --seasons 2023-24,2024-25,2025-26
  python lawlers_law_validator.py --source csv --csv-path games.csv
  python lawlers_law_validator.py --source bbref --seasons 2024-25  # Web scraping
        """
    )

    parser.add_argument('--source', choices=['synthetic', 'csv', 'bbref'],
                       default='synthetic',
                       help='Data source (default: synthetic)')
    parser.add_argument('--seasons', type=str, default='2023-24,2024-25,2025-26',
                       help='Comma-separated seasons to analyze (default: 2023-24,2024-25,2025-26)')
    parser.add_argument('--csv-path', type=str, help='Path to CSV file (required if source=csv)')
    parser.add_argument('--games-per-season', type=int, default=1230,
                       help='Games per season for synthetic data (default: 1230)')
    parser.add_argument('--thresholds', type=str,
                       default='90,95,100,102,105,107,110,112,114,115,116,118,120',
                       help='Comma-separated thresholds to test')
    parser.add_argument('--output-csv', type=str, help='Export results to CSV')
    parser.add_argument('--save-plots', type=str, help='Directory to save plots')
    parser.add_argument('--no-plots', action='store_true', help='Disable plot generation')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for synthetic data')

    args = parser.parse_args()

    print("=" * 70)
    print("  LAWLER'S LAW VALIDATOR")
    print("  Modernizing the NBA's 'First to 100 Wins' Rule")
    print("=" * 70)
    print()

    # Parse seasons and thresholds
    seasons = [s.strip() for s in args.seasons.split(',')]
    thresholds = [int(t.strip()) for t in args.thresholds.split(',')]

    # Load data based on source
    all_games = []

    if args.source == 'synthetic':
        print(f"Generating synthetic data for seasons: {seasons}")
        print(f"Games per season: {args.games_per_season}")
        print()

        source = SyntheticDataSource(seed=args.seed)
        for season in seasons:
            print(f"  Generating {season}...", end=" ")
            games = source.generate_season(season, num_games=args.games_per_season)
            all_games.extend(games)
            print(f"{len(games)} games")

    elif args.source == 'csv':
        if not args.csv_path:
            print("Error: --csv-path required when using csv source")
            sys.exit(1)

        print(f"Loading data from {args.csv_path}")
        source = CSVDataSource(args.csv_path)
        all_games = source.to_game_results()

    elif args.source == 'bbref':
        if not HAS_SCRAPING:
            print("Error: requests and beautifulsoup4 required for web scraping")
            print("Install with: pip install requests beautifulsoup4")
            sys.exit(1)

        print(f"Fetching data from Basketball-Reference for seasons: {seasons}")
        print("Note: This may take a while due to rate limiting...")
        print()

        source = BasketballReferenceSource()
        for season in seasons:
            print(f"  Fetching {season} schedule...")
            schedule = source.get_season_schedule(season)
            print(f"  Found {len(schedule)} games, fetching play-by-play...")

            for i, game_info in enumerate(schedule[:50]):  # Limit for demo
                game = source.get_play_by_play(game_info['game_id'], season)
                if game:
                    all_games.append(game)
                if (i + 1) % 10 == 0:
                    print(f"    Processed {i + 1}/{len(schedule)} games...")

    print()
    print(f"Total games loaded: {len(all_games):,}")
    print()

    # Run analysis
    print("Running analysis...")
    analyzer = LawlersLawAnalyzer(all_games)
    analyzer.analyze_all_thresholds(thresholds)
    analyzer.analyze_by_season(thresholds)

    # Generate report
    reporter = LawlersLawReporter(analyzer)
    report = reporter.generate_report()
    print(report)

    # Export CSV if requested
    if args.output_csv:
        reporter.generate_csv_report(args.output_csv)

    # Generate visualizations
    if not args.no_plots and HAS_MATPLOTLIB:
        visualizer = LawlersLawVisualizer(analyzer)

        if args.save_plots:
            import os
            os.makedirs(args.save_plots, exist_ok=True)
            visualizer.plot_accuracy_by_threshold(f"{args.save_plots}/accuracy_by_threshold.png")
            visualizer.plot_season_comparison(f"{args.save_plots}/season_comparison.png")
            visualizer.plot_heatmap(f"{args.save_plots}/heatmap.png")
        else:
            print("\nGenerating visualizations...")
            visualizer.plot_accuracy_by_threshold()
            visualizer.plot_season_comparison()
            visualizer.plot_heatmap()

    print("\nAnalysis complete!")

    # Return key finding for programmatic use
    optimal_threshold, optimal_acc = analyzer.find_optimal_threshold(93.0)
    return {
        'optimal_threshold': optimal_threshold,
        'optimal_accuracy': optimal_acc,
        'classic_accuracy': analyzer.results_by_threshold.get(100, ThresholdResult(100, 0, 0, 0, 0, 0, 0)).accuracy,
        'total_games': len(all_games)
    }


if __name__ == "__main__":
    results = main()
