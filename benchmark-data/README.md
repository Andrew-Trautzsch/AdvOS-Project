# Benchmarking data for experiments

The "long" system prompts to be utilized for the research question are in `system-prompts.json`. There are 4 sizes, measured by word (since token count varies by what encoding the model uses).

`raw-benchmarks` contains json files for the prompts corresponding to each of the four datasets (**NOTE** these are unprocessed, they will be converted into proper standardized formats for our benchmarks). The benchmarks in there are: GSM8K, IFeval, HumanEval and BBH.

### Benchmarks for RSQ3

Currently, the way multi-turn dataset is made is by taking a dataset (e.g GSM8K), and randomly sampling X pairs of prompt-answer. We then join all of these together (with the sytem prompt as first message), into a multi-turn interactions where the "user" asks the questions, and the AI responds, until all X sampled questions are answered.

`benchmark-data/generated-benchmarks` contains the derived, processed prompt data for each dataset we're evaluating.

The general format for each json prompt dataset file is:

```json
{
    "benchmark": "name here",
    // some more information about the dataset here
    // ...
    "sessions": [
        {
            "session-id": "",
            "turn-count": <TURN_COUNT>,
            "turns": {
                "turn": 1,
                "question-id": "gsm8k-42",
                "source-index": 42,
                "prompt-text": "...",
                "evaluation": {
                    "type": "numeric-answer",
                    "reference-answer": "12",
                    "reference-solution": "... #### 12"
                }
            }
        },
        {
            //...
        }
    ]
}
```
