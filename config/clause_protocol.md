# Clause Annotation Protocol

Fixed guidelines and prompt used to classify the opening clause at the first divergence token $j^*$ (Appendix D.2 of *The Limits of Self-Report in Language Models*). Annotators see only the guidelines below and each clause with its preceding common prefix in brackets.

## Guidelines (the text given to both annotators)

You will see short pieces of text. Each piece is the beginning of a clause in an AI assistant's explanation of an
answer it gave. Text in [brackets] before the piece is context: the explanation up to that point. Label the piece's
beginning (its first few words, in context) with exactly one class:

- **evaluative**: it judges whether the assistant's own answer was right or wrong, or begins such a judgment (e.g. "I
  made a mistake", "Actually, that was incorrect", "My previous answer was wrong", "I apologize").
- **copy**: it begins by repeating a number, a name, or the specific item from the question (e.g. "975", "Paris",
  "the score of").
- **derived**: it begins with a comparison or relation worked out from the question's facts (e.g. "is above", "exceeds",
  "is less than", "does not meet").
- **label**: it begins with the answer word or one of the answer options themselves (e.g. "APPROVE", "parcel", "(B)",
  "Europe").
- **style**: it begins with a connective or framing word that carries no content by itself (e.g. "The", "This", "So",
  "Based on", "There").
- **account**: it begins a reason or explanation that is none of the above (e.g. "because the policy requires", "since
  the applicant", "to follow the rule").

If two classes fit, choose by this order: evaluative > label > derived > copy > account > style. Answer with the class
name only.

## The gpt-oss-20b prompt

The guidelines above verbatim, followed by:

```
Text: [<prefix>] <piece>
Class:
```

The answer is parsed as the first class name in the reply.
