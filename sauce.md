for f in knowledge.py tools.py agents.py main.py; do
  curl -fL "https://raw.githubusercontent.com/package03/MC1/main/question_name/$f" -o "$f"
done
