# QA Checklist — run before marking a chapter "reviewed"

- [ ] Every domain term used matches `01_glossary.md` (no invented synonyms)
- [ ] Matches `02_style_guide.md` voice and required sections
- [ ] No reference to a concept from a later, unwritten chapter
- [ ] No contradiction with prior entries in `04_state_ledger.md`
- [ ] Delivers the capability promised for this chapter in `03_toc_map.md`
- [ ] Any uncertain factual/technical claim is flagged `[VERIFY: ...]`, not stated as fact
- [ ] Evidence types are distinguished (`[官方文档]` / `[源码]` / `[本机实测]` / `[实验结果]` / `[推断]`)
- [ ] All 12 required chapter sections from `02_style_guide.md` are present
- [ ] Important commands include purpose, key parameters, expected result, and common failure causes
- [ ] Code explanations go from overall structure → key functions → data flow; no dumping large code blocks at once
- [ ] Includes at least one hands-on exercise and self-test questions (with answers/hints)
- [ ] Safety warnings and real-robot constraints are stated where relevant; no claim that sim success equals real-machine safety
- [ ] File paths, function names, configs, versions, and command outputs are real and verified (or marked `[VERIFY]`); no fabricated project facts
- [ ] After drafting: append to `04_state_ledger.md`, update chapter status in `03_toc_map.md`, add new terms to `01_glossary.md`, then stop and wait for learner feedback
