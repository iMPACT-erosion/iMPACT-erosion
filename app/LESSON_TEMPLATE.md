# A question-led Streamlit lesson

Use [Start 1](pages/01_S1_Climate_Gaps.py) for the page structure and
[Start 11](pages/11_S11_Sediment_Yield.py) for the progression from a small example to field evidence.
Keep the learner-facing page in English.

## Four short steps

| Step | What learners do | Example from Start 1 |
|---|---|---|
| Read | Inspect a small diagram and commit to a prediction. | Distinguish an empty gauge from an absent reading. |
| Fill | Change one input and compare against an unchanged reference. | Compare three possible weather records on the same dates. |
| Test | Check a prediction against evidence the model did not use. | Hide readings before fitting, then inspect the largest daily error. |
| Decide | Advise a person, explain a limitation and check understanding. | Decide whether the simulated day establishes that a storm occurred. |

Choose a short verb specific to each experiment. For a terrain lesson, try **Read**, **Drain**, **Test** and **Decide**.
When field observations are unavailable, check a physical limit or a known example and explain what that check establishes.

## Reusable page structure

```python
from lesson_ui import finish, lesson_header, predict

def main():
    read, try_it, test, decide = lesson_header(
        lesson, title, opening_question, site_and_period, steps, icon
    )
    with read:
        show_example()
        predict(prompt, hints_by_answer, correct_answer, explanation, unique_key)
    with try_it:
        run = experiment()
    with test:
        check_evidence(run)
    with decide:
        advise(run)
        finish(lesson, next_page, next_label)
```

The example shows the interface. Supply the lesson-specific functions and values.
Use an existing key from `iMPACTools.learning.CHECKS` such as `Start 1`.
Pass a dictionary of answer labels and hints to `predict`, with an empty hint for the correct answer.

## Before sharing

- Put essential controls beside their output. Start with a useful example and make it reproducible.
- Use ordinary words, dates and units. Give each chart a text equivalent. Distinguish measured and modelled values with shape or labels as well as colour.
- Keep scientific inputs and exports compatible with the matching notebook. Explain assumptions and advanced statistics inside an expander.
- Separate temporary test data from the saved scenario. Flag generated values and preserve measured inputs.
- Check every tab at phone and desktop widths. Try an extreme setting, change a previous step, check the feedback and open the next lesson.
