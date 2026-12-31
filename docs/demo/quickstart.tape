# Reproducible Threadline quickstart demo (no model calls).
# From a checkout with `threadline` on PATH (e.g. after `pip install -e .`):
#   vhs docs/demo/quickstart.tape
# Requires: vhs, ttyd, chrome/chromium, and ffmpeg.

Output docs/demo/quickstart.gif

Set Shell bash
Set FontSize 16
Set Width 1200
Set Height 700
Set TypingSpeed 45ms
Set PlaybackSpeed 1.0
Set Theme "Catppuccin Mocha"
Set Padding 16

Hide
Type `command -v threadline >/dev/null || export PATH="/tmp/threadline-venv/bin:$PATH"`
Enter
Type `cd "$(mktemp -d)"`
Enter
Type `clear`
Enter
Show

Type `# Threadline quickstart — local memory, no model calls`
Enter
Sleep 800ms

Type `threadline --data-dir .threadline init customer-42`
Enter
Sleep 900ms

Type `threadline --data-dir .threadline remember customer-42 "customer-42" preference "email updates" --source support-turn-1`
Enter
Sleep 1200ms

Type `threadline --data-dir .threadline recall customer-42 "How should customer 42 be contacted?"`
Enter
Sleep 1400ms

Type `threadline --data-dir .threadline remember customer-42 "customer-42" preference "phone updates" --operation update --source support-turn-2`
Enter
Sleep 1200ms

Type `threadline --data-dir .threadline recall customer-42 "How should customer 42 be contacted?"`
Enter
Sleep 1400ms

Type `threadline --data-dir .threadline inspect customer-42`
Enter
Sleep 2000ms

Type `# phone updates supersedes email updates; history is retained`
Enter
Sleep 2500ms
