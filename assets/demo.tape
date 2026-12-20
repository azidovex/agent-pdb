# agent-pdb flagship workflow demo
# Run from repo root: vhs assets/demo.tape

Output assets/demo.gif

Set Shell "bash"
Set FontFamily "DejaVu Sans Mono"
Set FontSize 14
Set Width 1060
Set Height 640
Set Padding 20
Set Theme "TokyoNight"
Set TypingSpeed 35ms
Set Framerate 24
Set WindowBar Colorful
Set BorderRadius 10
Set Margin 14
Set MarginFill "#090D16"

Hide
Type "export PS1='\[\e[38;5;75m\]$\[\e[0m\] '"
Enter
Type "rm -rf .agent_pdb && clear"
Enter
Sleep 400ms
Show

# 1. Record a failing agent run (negative refund bug at step 3)
Type "uv run python examples/support_agent.py"
Enter
Sleep 2.5s

Hide
Type `RUN1=$(uv run python -c "from agent_pdb import TraceStore; print(TraceStore().list_runs()[0].run_id[:10])") && clear`
Enter
Sleep 1.5s
Show

# 2. Inspect the recorded run timeline and pinpoint the failure
Type "uv run agent-pdb inspect $RUN1"
Enter
Sleep 3.5s

Hide
Type "clear"
Enter
Sleep 300ms
Show

# 3. Time-travel replay from step 3 with the fixed agent (steps 1-2 mocked, 0 side effects)
Type "uv run agent-pdb replay $RUN1 --from-step 3 --script examples/support_agent.py:run_fixed_agent"
Enter
Sleep 3s

Hide
Type `RUN2=$(uv run python -c "from agent_pdb import TraceStore; print(TraceStore().list_runs()[0].run_id[:10])") && clear`
Enter
Sleep 1.5s
Show

# 4. Diff the failed run against the replayed fix
Type "uv run agent-pdb diff $RUN1 $RUN2"
Enter
Sleep 4.5s
