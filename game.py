import argparse
import json
import os
import sys
import time
import random
import requests
from dataclasses import dataclass
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

# ======================
# Config
# ======================
OLLAMA_API_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3:270m"

# Encounter tuning
NORMALS_TO_BOSS = 3            # defeat this many normal monsters to trigger boss
ENCOUNTER_CHANCE = 0.6         # chance of a normal encounter after each story beat (until boss time)

# Player tuning
PLAYER_START_HP = 100
PLAYER_MAX_HP = 120            # can overheal a bit on perfect guesses

# Monster tuning
NORMAL_HP = 35
BOSS_HP = 120

# Damage rules for number guessing:
# - target is in [1..10]
# - d = abs(guess - target)
# * if d == 0: monster takes big damage + player heals
# * if d in [1,2]: monster takes medium/small damage
# * if d >= 3: player takes damage scaling with distance
PERFECT_DAMAGE = 35
PERFECT_HEAL = 10
CLOSE_DAMAGE = {1: 30, 2: 18}  # distance -> damage to monster
FAR_DAMAGE_PER_STEP = 6        # damage to player = (d - 2) * FAR_DAMAGE_PER_STEP

# ======================
# Utilities
# ======================
def safe_input(prompt: str, default: str | None = None) -> str | None:
    """
    Read input safely. If stdin is non-interactive/closed or EOFError occurs,
    return default instead of crashing.
    """
    try:
        if sys.stdin and sys.stdin.isatty():
            return input(prompt)
        else:
            # non-interactive
            if default is not None:
                print(f"{prompt}{default}  [auto]")
            return default
    except EOFError:
        if default is not None:
            print(f"{prompt}{default}  [auto: EOF]")
        return default

# ======================
# Ollama client
# ======================
@retry(
    wait=wait_exponential(multiplier=1, min=2, max=10),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type(requests.exceptions.ConnectionError),
    reraise=True
)
def _send_ollama_request(data, headers):
    resp = requests.post(OLLAMA_API_URL, headers=headers, data=json.dumps(data))
    resp.raise_for_status()
    return resp.json()

def send_prompt_to_ollama(prompt):
    headers = {"Content-Type": "application/json"}
    data = {"model": MODEL_NAME, "prompt": prompt, "stream": False}
    try:
        print("attempting to connect to ollama...")
        result = _send_ollama_request(data, headers)
        return (result.get("response") or "").strip()
    except requests.exceptions.ConnectionError as e:
        print(f"\nerror: could not connect to ollama after multiple retries. "
              f"ensure 'ollama run {MODEL_NAME}' is running. details: {e}")
        return None
    except requests.exceptions.RequestException as e:
        print(f"\nan error occurred with the ollama request: {e}")
        return None

# ======================
# ASCII monsters
# ======================
def draw_tiny_monster():
    art = r"""
   .-.
  (o o)
  | O \
  \   /
   `~' 
"""
    print(art)

def draw_boss_monster():
    art = r"""
        ________________
      /                 \
     /   THE DREADED     \
    /      D R A K O      \
   /________________________\
        /\   /\   /\ 
       /  \_/  \_/  \
      |   (•)  (•)   |
      |      __      |
      |  \  /__\  /  |
       \    \__/    /
        \   ____   /
         \_/    \_/
"""
    print(art)

# ======================
# Combat system
# ======================
@dataclass
class Entity:
    name: str
    hp: int
    max_hp: int

def clamp(n, lo, hi):
    return max(lo, min(hi, n))

def get_guess(non_interactive: bool) -> int:
    """Get a guess from the player (1..10). In auto mode, pick randomly."""
    if non_interactive:
        g = random.randint(1, 10)
        print(f"guess a number between 1 and 10: {g}  [auto]")
        return g

    while True:
        raw = safe_input("guess a number between 1 and 10: ")
        try:
            val = int(raw) if raw is not None else random.randint(1, 10)
            if 1 <= val <= 10:
                return val
            print("please enter an integer from 1 to 10.")
        except (TypeError, ValueError):
            print("please enter an integer from 1 to 10.")

def take_turn(player: Entity, monster: Entity, non_interactive: bool) -> tuple[bool, bool]:
    """
    One round of guessing combat.
    Returns (player_dead, monster_dead).
    """
    target = random.randint(1, 10)
    guess = get_guess(non_interactive)
    d = abs(guess - target)

    # Resolve
    if d == 0:
        dmg = PERFECT_DAMAGE
        monster.hp -= dmg
        player.hp = clamp(player.hp + PERFECT_HEAL, 0, PLAYER_MAX_HP)
        print(f"perfect! target was {target}. monster takes {dmg} damage; you heal {PERFECT_HEAL} (HP={player.hp}/{player.max_hp}).")
    elif d in CLOSE_DAMAGE:
        dmg = CLOSE_DAMAGE[d]
        monster.hp -= dmg
        print(f"nice! target was {target}. you're close (|Δ|={d}). monster takes {dmg} damage (HP={monster.hp}/{monster.max_hp}).")
    else:
        dmg = (d - 2) * FAR_DAMAGE_PER_STEP
        player.hp -= dmg
        print(f"ouch! target was {target}. you're far (|Δ|={d}). you take {dmg} damage (HP={player.hp}/{player.max_hp}).")

    return (player.hp <= 0, monster.hp <= 0)

def fight_monster(player: Entity, boss: bool, non_interactive: bool) -> bool:
    """
    Returns True if player wins the fight, False if player dies.
    """
    if boss:
        print("\nA BOSS appears!\n")
        draw_boss_monster()
        monster = Entity("Drako, The Dreaded", BOSS_HP, BOSS_HP)
    else:
        print("\nA tiny monster appears!\n")
        draw_tiny_monster()
        monster = Entity("Gobblin", NORMAL_HP, NORMAL_HP)

    while player.hp > 0 and monster.hp > 0:
        player_dead, monster_dead = take_turn(player, monster, non_interactive)
        if monster_dead:
            print(f"\nYou defeated {monster.name}!\n")
            return True
        if player_dead:
            print("\nYou collapse... Game Over.\n")
            return False

    # Fallback (shouldn't happen)
    return player.hp > 0

# ======================
# Game loop
# ======================
def start_game(choice_arg: int | None = None, auto: bool = False, max_turns: int = 8):
    player = Entity("Hero", PLAYER_START_HP, PLAYER_MAX_HP)

    print("welcome to the dynamic d&d cli game!")
    print("your journey begins...\n")

    scenarios = [
        "you find yourself at the entrance of a dark cave.",
        "a mysterious old wizard approaches you in a bustling market.",
        "you wake up in a strange forest with no memory of how you got there."
    ]

    for i, scenario in enumerate(scenarios, start=1):
        print(f"{i}. {scenario}")

    non_interactive = not (sys.stdin and sys.stdin.isatty())
    use_auto = auto or non_interactive

    # Scenario selection
    if choice_arg is not None and 1 <= choice_arg <= len(scenarios):
        current_scenario = scenarios[choice_arg - 1]
    elif choice_arg is not None:
        print(f"[warning] --choice {choice_arg} is out of range; defaulting to 1.")
        current_scenario = scenarios[0]
    elif use_auto:
        print("\nchoose your starting scenario (enter number): 1  [auto]")
        current_scenario = scenarios[0]
    else:
        while True:
            raw = safe_input("\nchoose your starting scenario (enter number): ")
            try:
                choice = int(raw) if raw is not None else 1
                if 1 <= choice <= len(scenarios):
                    current_scenario = scenarios[choice - 1]
                    break
                print("invalid choice. please enter a number from the list.")
            except (TypeError, ValueError):
                print("invalid input. please enter a number.")

    print(f"\nyou chose: {current_scenario}")
    print("let the adventure begin!\n")

    game_history = [current_scenario]
    turns_taken = 0
    normals_defeated = 0
    boss_defeated = False

    while True:
        turns_taken += 1

        # Narrative beat
        prompt = (
            "You are a Dungeon Master for a text-based D&D game. "
            f"The current situation is: {current_scenario}. "
            f"The player's health is {player.hp}. "
            "Describe what happens next in 2-4 concise sentences and then provide 2-3 interactive choices "
            "(e.g., '1. investigate the sound', '2. hide', '3. run away'). "
            "No combat in this narration; keep it focused on story and choices.\n"
        )

        print("\ngenerating next part of the story...\n")
        ollama_response = send_prompt_to_ollama(prompt)
        if not ollama_response:
            print("exiting game due to ollama error.")
            break

        current_scenario = ollama_response
        game_history.append(current_scenario)
        print(current_scenario)

        # Decide if combat happens
        should_spawn_boss = (normals_defeated >= NORMALS_TO_BOSS) and not boss_defeated
        spawn_normal = (not should_spawn_boss) and (random.random() < ENCOUNTER_CHANCE)

        if should_spawn_boss or spawn_normal:
            won = fight_monster(player, boss=should_spawn_boss, non_interactive=use_auto)
            if not won:
                break
            if should_spawn_boss:
                boss_defeated = True
                print("With the boss fallen, peace returns. You WIN the game! 🎉\n")
                break
            else:
                normals_defeated += 1

        # Exit conditions for auto/non-interactive mode
        if use_auto:
            if turns_taken >= max_turns:
                print("\n[auto] reached max turns. thanks for playing!")
                break
            time.sleep(0.4)  # readability
            continue

        # Interactive continuation
        action = (safe_input("\nwhat do you do? (type 'quit' to end or press enter to continue): ", default="") or "").lower()
        if action == "quit":
            print("\nthanks for playing!")
            break

def main():
    parser = argparse.ArgumentParser(description="Dynamic D&D CLI game (Ollama-powered) with guessing combat.")
    parser.add_argument("--choice", type=int, help="starting scenario number (1..N)")
    parser.add_argument("--auto", action="store_true", help="run without user input (non-interactive/CI)")
    parser.add_argument("--turns", type=int, default=8, help="max turns in --auto mode (default: 8)")
    args = parser.parse_args()

    # allow env var as an alternative to --choice
    env_choice = os.getenv("START_SCENARIO")
    choice_arg = args.choice
    if choice_arg is None and env_choice:
        try:
            choice_arg = int(env_choice)
        except ValueError:
            print(f"[warning] START_SCENARIO={env_choice!r} is not an integer; ignoring.")

    start_game(choice_arg=choice_arg, auto=args.auto, max_turns=args.turns)

if __name__ == "__main__":
    main()
