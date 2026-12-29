# Study checkpoints

This is a public learning journal. The owner wants the study dialogue, exercises, experiments and small developments saved on GitHub at meaningful checkpoints. Examples include finishing a topic or exercise, completing a reproducible experiment, and an explicit request to save progress. Ordinary follow-up questions can accumulate between checkpoints. No scheduled uploads.

1. Check the last dated entry in `conversations/` and `journal.md`. At a checkpoint, append the new project-related learner questions and tutor replies in order. Use the visible study conversation since the previous checkpoint. Preserve reasoning, attempts and corrections. Label any summaries or omissions. Do not invent missing exchanges. Use relative links and GitHub math. Update the conversation index.
2. Keep private asides, credentials, personal contact details, local paths, unrelated chats, system instructions, tool output and raw session exports out of the public record. Inspect notebook outputs and new files. Exclude large data and model weights.
3. Record what the learner demonstrated, what the reference implementation demonstrated and which question comes next in `journal.md`. Include source links, assumptions, commands, seeds and limitations for new results in `research/` or the relevant lab. Do not mark exercises complete based on reference tests.
4. Check affected code and links. Run `python check.py --reference` for the reference code. The learner workbook may contain unfinished exercises. Stage only reviewed project changes. Commit as the user only, with no Co-Authored-By trailers.
5. Use SSH for all GitHub interactions. The origin for both fetching and pushing is `git@github.com:Akirakato1/language-models-from-scratch.git`. Push the checkpoint on main and verify that `git ls-remote origin refs/heads/main` matches `git rev-parse HEAD`. Preserve unrelated work and never force-push. If publication is blocked, keep the local commit and explain what remains.

## Lesson appendices

When the learner writes `Appendix: <question>`, give a short, self-contained clarification using the current lesson’s notation. Answer just that question, then give the section or equation to resume from. Leave the main lesson and any open exercise in place.

At the next study checkpoint, keep the question, answer and any follow-up correction together in the dated conversation. Give each clarification a descriptive title and a stable link. Index it under the relevant lesson in `conversations/README.md` and link back to the exact place in the lesson. Reuse existing entries and label summaries. A clarification alone does not require a separate push.

## Vocabulary appendix

When introducing a key term, add it to `vocabulary/terms.json` under the relevant topic with a plain-language definition and a concrete example from the lesson. Link each topic to the lesson using a repo-relative path. Reuse existing entries and keep topic and term IDs stable for links and future HTML navigation. Run `python vocabulary/build.py` to refresh the Markdown appendix and `python vocabulary/build.py --check` before publishing it with the next study checkpoint.
