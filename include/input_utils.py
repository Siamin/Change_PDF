import os
import sys


class InputUtils:

    @staticmethod
    def ask_yes_no(question):
        while True:
            try:
                a = input(f"{question} [y/n]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                return False
            if a in ("y", "yes", "1"):
                return True
            if a in ("n", "no", "0"):
                return False
            print("Please enter y or n.")

    @staticmethod
    def ask_existing_file(prompt):
        while True:
            try:
                p = input(prompt).strip().strip('"').strip("'")
            except (EOFError, KeyboardInterrupt):
                print()
                sys.exit(1)
            if not p:
                print("Path is empty.")
                continue
            p = os.path.expanduser(p)
            if os.path.isfile(p):
                return p
            print(f"File not found:\n{p}")