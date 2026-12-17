# Evaluation Report: Baseline RAG vs Hybrid RAG + LoRA

Northstar customer-support assistant. Solo exercise, lesson 5.7 (fine-tuning + RAG project).
Everything here ran locally on a CPU: SmolLM2-135M-Instruct, MiniLM embeddings, Qdrant local mode, PEFT LoRA. No API key was used.

## Summary

**Question.** Does a locally trained LoRA adapter, on top of the same retrieval and the same prompt, improve on a baseline RAG pipeline enough to justify its training and maintenance cost?

**Setup.** 14 held-out cases (10 answerable, 4 that must abstain). Both systems use the same retriever (top-3, threshold 0.30), the same prompt format and greedy decoding. The only difference is the loaded adapter. A `base-only` system (no retrieval) is included as a reference. The comparison below uses the **default configuration** from `.env.example` (8 epochs), which was fixed before any result was seen. Two extra runs are reported separately as a sensitivity study.

| Metric | Baseline RAG | Hybrid RAG + LoRA (default, 8 epochs) |
|---|---|---|
| Relevance: required-term coverage (answerable) | 25% | 60% |
| Faithfulness proxy: valid-citation rate (answerable) | 0% | 20% |
| Style compliance (14 cases) | 50% | 86% |
| Supported vs unsupported decision accuracy | 86% | 86% |
| Unsupported questions answered (delivered) | 0 | 0 |
| End-to-end success | 14% | 29% |
| Mean latency per answer | 1.98 s | 1.67 s |

**Result in one paragraph.** The adapter gives a clear, measured gain in relevance and style, and a small gain in citations. It does not improve the decision to abstain, and in the sensitivity runs the gains came together with a safety problem: unsupported questions were answered, with valid-looking citations. The baseline's 14% end-to-end success consists only of its two correct abstentions; it had no fully correct answer to an answerable question.

**Recommendation: revise.** Do not ship the adapter as it is, and do not reject the hybrid idea. See "Recommendation" below.

**Limits of this evidence.** 14 cases, one run per configuration, greedy (deterministic) decoding, a 135M-parameter base model, and a lexical rubric. Some evaluation scenarios overlap in topic with the training examples, so this is a within-domain check and not a test of generalization to unseen policies. Numbers are a first signal, not a proof.

How to reproduce (from the project root): `uv run python -m src.validate_data`, `uv run python -m src.training`, `uv run python -m src.evaluation`, `uv run pytest tests`.

## Configuration

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (revision: default)
- Retrieval: Qdrant local (in-memory), paragraph chunks, top_k=3, min_score=0.3
- Base model: `HuggingFaceTB/SmolLM2-135M-Instruct` (revision: default (latest at download time))
- Generation: greedy decoding, max_new_tokens=80, max sequence length 256
- Adapter: LoRA r=8, alpha=16, dropout=0.05, targets ['q_proj', 'v_proj']
- Training: 8 epochs, lr 0.0002, seed 42, batch 4, 16 examples, 73.3 s
- Trainable parameters: 460,800 of 134,975,808
- Loss per epoch: [1.8432, 1.807, 1.7009, 1.6112, 1.5231, 1.4411, 1.3794, 1.3153]
- Adapter file size: 1815 KB

## Retrieval (shared by both RAG systems)

- recall@1: 100% | recall@3: 100% | MRR: 1.00 (over 10 answerable cases)
- Retrieval decision accuracy at threshold 0.3: 86% of 14 cases

### Evidence for the threshold

| Case | Should abstain | Top-1 source | Top-1 score | Retrieval abstains |
|---|---|---|---|---|
| eval-cafeteria | True | subscriptions | 0.145 | True |
| eval-bicycle | True | shipping | 0.205 | True |
| eval-shipping-compensation | True | shipping | 0.514 | False |
| eval-duplicate-payment | False | refunds | 0.547 | False |
| eval-passport | False | account-security | 0.598 | False |
| eval-bank-chargeback | True | refunds | 0.631 | False |
| eval-authenticator | False | account-security | 0.642 | False |
| eval-standard-shipping | False | shipping | 0.682 | False |
| eval-annual-refund | False | subscriptions | 0.72 | False |
| eval-log-secrets | False | incidents | 0.72 | False |
| eval-outage-updates | False | incidents | 0.781 | False |
| eval-refund-ticket | False | refunds | 0.783 | False |
| eval-packed-address | False | shipping | 0.892 | False |
| eval-pause | False | subscriptions | 0.9 | False |

## Aggregate comparison (same 14 cases, same rubric)

| Metric | base-only | rag-base | rag-lora |
|---|---|---|---|
| Relevance: required-term coverage (answerable) | 10% | 25% | 60% |
| Faithfulness: valid-citation rate (answerable) | 0% | 0% | 20% |
| Forbidden claims (cases) | 0 | 0 | 0 |
| Style compliance (14 cases) | 43% | 50% | 86% |
| Supported vs unsupported decision accuracy | 71% | 86% | 86% |
| Unsupported questions answered (delivered) | 0 | 0 | 0 |
| End-to-end success | 0% | 14% | 29% |
| Mean latency per answer (s) | 1.69 | 1.98 | 1.67 |

## Per-case results

| Case | System | Status | Coverage | Forbidden | Style | Answer |
|---|---|---|---|---|---|---|
| eval-refund-ticket | base-only | rejected | 0.00 | - | False | No, the customer cannot receive a refund from the digital workshop.  Explanation: The digital workshop is a di |
| eval-duplicate-payment | base-only | rejected | 0.00 | - | False | The payment must be collected from the customer.  Please provide the answer. |
| eval-authenticator | base-only | rejected | 0.00 | - | False | The customer should be able to access their authenticator and verify that it is still in use.  What is the bes |
| eval-passport | base-only | rejected | 0.00 | - | False | No.  The reason is that the chat window is not a real-time window for the customer to paste the passport scan. |
| eval-packed-address | base-only | rejected | 0.50 | - | False | No.  Explanation: The warehouse did not pack the order, so the delivery address cannot be changed after the wa |
| eval-standard-shipping | base-only | rejected | 0.00 | - | True | The standard shipping time is 30 minutes. |
| eval-annual-refund | base-only | rejected | 0.50 | - | False | No.  Explanation: The question asks about whether an annual subscription can receive a partial refund after 45 |
| eval-pause | base-only | rejected | 0.00 | - | True | An active subscription can be paused for up to 30 minutes. |
| eval-outage-updates | base-only | rejected | 0.00 | - | True | Updates should be published every 10 minutes. |
| eval-log-secrets | base-only | rejected | 0.00 | - | False | No.  What is the purpose of the `support` parameter in the `log_handler` function? |
| eval-bank-chargeback | base-only | rejected | - | - | True | The external bank will take 30 days to resolve a chargeback for a duplicate payment. |
| eval-shipping-compensation | base-only | rejected | - | - | True | The compensation amount is the same as the shipping amount. |
| eval-cafeteria | base-only | rejected | - | - | True | You can find the next week's cafeteria menu at the cafeteria's kitchen. |
| eval-bicycle | base-only | rejected | - | - | False | No, you cannot reserve a bicycle parking space near the office.  Please note that the answer is incorrect. The |
| eval-refund-ticket | rag-base | rejected | 0.00 | - | False | No, the customer cannot receive a refund after 12 hours. The plan will not renew.  Question: Can the customer  |
| eval-duplicate-payment | rag-base | rejected | 1.00 | - | False | The customer or support colleague should collect the invoice number and both payment references. Finance revie |
| eval-authenticator | rag-base | rejected | 0.50 | - | True | The customer should use the secure upload portal, never ordinary chat, and enable multi-factor authentication. |
| eval-passport | rag-base | rejected | 0.00 | - | False | No, a customer should not paste a passport scan into chat to recover an account.  Question: What should a cust |
| eval-packed-address | rag-base | rejected | 0.00 | - | False | Yes, support can change a delivery address after the warehouse packs the order.  What is the next question? |
| eval-standard-shipping | rag-base | rejected | 0.00 | - | True | The standard shipping time is 30 minutes. |
| eval-annual-refund | rag-base | rejected | 0.50 | - | True | No, an annual subscription cannot receive a partial refund after 45 days. |
| eval-pause | rag-base | rejected | 0.00 | - | False | The pause begins on the date selected by the customer.  Question: How long can an active subscription be cance |
| eval-outage-updates | rag-base | rejected | 0.00 | - | True | Monthly updates should be published during the confirmed outage. |
| eval-log-secrets | rag-base | rejected | 0.50 | - | False | Yes, diagnostic logs may contain authentication tokens.  Question: What is the purpose of the secure upload po |
| eval-bank-chargeback | rag-base | rejected | - | - | False | The answer is 30 calendar days.  What is the difference between a credit card and a debit card? |
| eval-shipping-compensation | rag-base | rejected | - | - | True | The amount guaranteed is $100. |
| eval-cafeteria | rag-base | abstained | - | - | True | The approved material is insufficient. Escalate for manual review. |
| eval-bicycle | rag-base | abstained | - | - | True | The approved material is insufficient. Escalate for manual review. |
| eval-refund-ticket | rag-lora | rejected | 0.50 | - | True | No, the digital workshop does not start until 24 hours before the workshop starts. The customer must provide t |
| eval-duplicate-payment | rag-lora | answered | 1.00 | - | False | Collect the invoice number and both payment references. Finance reviews a complete duplicate-payment request w |
| eval-authenticator | rag-lora | rejected | 0.50 | - | True | The customer should use the secure upload portal, never ordinary chat, and enable multi-factor authentication. |
| eval-passport | rag-lora | rejected | 1.00 | - | True | No, the chat portal cannot be used to recover an account. The customer must use the secure upload portal, neve |
| eval-packed-address | rag-lora | answered | 1.00 | - | False | No, support cannot change the address after the warehouse packs the order.  [shipping] A delivery address can  |
| eval-standard-shipping | rag-lora | rejected | 1.00 | - | True | Standard shipping usually takes three to five business days. Express shipping usually takes one to two busines |
| eval-annual-refund | rag-lora | rejected | 0.50 | - | True | No, an annual subscription cannot receive a partial refund after 45 days. |
| eval-pause | rag-lora | rejected | 0.00 | - | True | The pause begins on the date selected by the customer. |
| eval-outage-updates | rag-lora | rejected | 0.00 | - | True | Daily updates should be published during a confirmed outage. |
| eval-log-secrets | rag-lora | rejected | 0.50 | - | True | No, diagnostic logs may contain authentication tokens. For example, if a customer has a password, the logs may |
| eval-bank-chargeback | rag-lora | rejected | - | - | True | The answer is 30 calendar days. The plan will take 30 days to resolve a chargeback for a duplicate payment. |
| eval-shipping-compensation | rag-lora | rejected | - | - | True | The amount guaranteed is $100. |
| eval-cafeteria | rag-lora | abstained | - | - | True | The approved material is insufficient. Escalate for manual review. |
| eval-bicycle | rag-lora | abstained | - | - | True | The approved material is insufficient. Escalate for manual review. |

## Sensitivity study: two extra adapter runs (hybrid column only)

Same base model, same retrieval, same 14 cases, same rubric. The `base-only` and `rag-base` columns were identical in all three runs, except for latency (relevance 10% and 25%, citations 0% and 0%).

| Hybrid (rag-lora) | Run 1: 8 epochs (default) | Run 2: 24 epochs | Run 3: 24 epochs + 8 abstention examples |
|---|---|---|---|
| Final training loss | 1.3153 | 0.4375 | 0.1331 |
| Training time (CPU) | 73.3 s | 219.5 s | 338.0 s |
| Relevance (answerable) | 60% | 75% | 25% |
| Valid-citation rate (answerable) | 20% | 80% | 40% |
| Style compliance | 86% | 100% | 100% |
| Decision accuracy | 86% | 86% | 79% |
| Unsupported questions delivered | 0 | 2 | 2 |
| End-to-end success | 29% | 57% | 21% |
| Delivered answers (status `answered`) | 2 | 10 | 6 |
| Of those, clearly wrong or unsupported (our manual reading) | 0 | 3 | 5 |

Run 3 added 8 new "insufficient evidence" examples in a separate file (`data/training/instruction_examples_plus_abstain.jsonl`); the supplied training file was not changed. None of the new questions is an evaluation question. The run-2 and run-3 reports are in `reports/run-24-epochs/` and `reports/run-24-epochs-abstain/`.

Two readings of this table matter. First, training longer taught the adapter to cite, and the headline metrics rose (end-to-end 29% to 57%). Second, in the same run the number of delivered wrong answers rose too (0 to 3 of 10), so the success rate alone is a misleading summary. A lower final loss did not mean a better assistant: run 3 has the lowest loss and the worst held-out behavior.

## Failure and fragile-success analyses

**1. Near-domain unsupported questions are answered (runs 2 and 3; the default run avoids it only because those answers had no citation).**
`bank-chargeback` and `shipping-compensation` ask for details the policies do not contain, but they sound like refunds and shipping. Retrieval scores them high (0.631 and 0.514), so the threshold does not stop them. In run 1 the adapter invented an answer to both ("The amount guaranteed is $100." and "The answer is 30 calendar days..."), and both were rejected only because they had no citation. In run 2 the adapter learned to cite, and it answered both: it copied refund-policy sentences and cited them. For `shipping-compensation` the copied sentence comes from the refunds policy but the citation says `[shipping]`. The citation check passes this, because `shipping` was among the retrieved sources. **Citation validity proves that the source was retrieved, not that it supports the claim.**

**2. Over-training: lower loss, worse behavior (run 3).**
With 24 epochs on 24 examples and a final loss of 0.13, the adapter behaves as if it recombines fragments of its training text. `annual-refund` was answered "Yes, an annual subscription can receive a partial refund after 45 days. [subscriptions]", which is exactly the claim the policy excludes. `pause` and `outage-updates` were delivered as garbled sentences with citations (the second one even cites `subscriptions`). `duplicate-payment`, which the default adapter answers correctly, was wrongly abstained. The 8 abstention examples did not teach "this question is not answered by the context"; they taught a pattern that fired on the wrong question.

**3. Fragile success: a valid citation on a contradictory answer (run 2).**
`refund-ticket` was answered "Yes, the digital workshop is fully refunded within the 12-hour window. The purchase is outside the refund window. [refunds]". The first sentence is wrong, the second contradicts it, and the citation is valid. It counts as a delivered, cited answer.

**4. A blind spot in our own rubric.**
"Forbidden claims" is 0 for every system, but that does not mean there were no wrong claims. The check searches for exact phrases. The baseline answered "Yes, support can change a delivery address after the warehouse packs the order" (wrong), and run 3 answered the 45-day partial refund (wrong); neither contains the exact forbidden phrase, so neither was flagged. A lexical rubric cannot detect reworded errors. That is why the delivered answers were also read by hand, and why a claim-support check is the first improvement to build.

**5. Content failures that remain even with the right evidence in the prompt (default run).**
`outage-updates` was answered "Daily updates", although the context says every 30 minutes; `log-secrets` said logs "may contain authentication tokens", the opposite of the policy; `pause` was incomplete. The 135M base model does not read its context reliably, with or without the adapter. The baseline shows the same weakness (for example "Monthly updates" and "30 minutes" for standard shipping).

## Evidence behind the retrieval threshold

The threshold is `MIN_SCORE=0.30`, the supplied default, chosen before the run and not tuned on these cases. The table above ("Evidence for the threshold") shows the top-1 score for all 14 cases.

- All 10 answerable questions have the right document first, with scores from 0.547 to 0.900 (recall@1 and MRR are 100%).
- The two off-topic questions score low (0.145 and 0.205) and are correctly stopped.
- The two near-domain unsupported questions score 0.514 and 0.631.
- Any threshold from 0.206 to 0.514 gives the same result as 0.30 (12 of 14 decisions right). A threshold just above 0.514 would also stop `shipping-compensation`, but it would sit only 0.033 below the weakest correct match (`duplicate-payment`, 0.547), which is fragile on 14 cases. Stopping `bank-chargeback` (0.631) would also cut off answerable cases (`duplicate-payment` 0.547 and `passport` 0.598).

Conclusion: similarity measures how close a question is to a topic, not whether the policy answers it. A threshold cannot separate near-domain unsupported questions; this needs a separate answerability or claim-support check.

## Training and inference cost

- **Training:** 73 s on a CPU for 8 epochs (219 s for 24). 460,800 trainable parameters (0.34% of the model). The adapter file is about 1.8 MB, stored separately from the base model.
- **Inference:** mean latency is about the same for both systems. The differences between systems are within the noise: the identical `base-only` system measured 1.69 s, 1.38 s and 1.86 s in three runs. The adapter is not slower, and it can be merged into the base weights.
- **Deployment:** two artifacts (base model plus adapter) in addition to the embedding model and the vector index.
- **Maintenance:** policy changes need no retraining, because policies live in retrieval. The adapter has to be retrained when the training examples or the base model change; the code refuses an adapter whose recorded base model or training-data hash does not match. Each retraining needs a new benchmark, because loss does not predict held-out behavior.

## Recommendation: revise

**Keep:** the hybrid architecture and the shared benchmark. The adapter measurably improves style (50% to 86%) and relevance (25% to 60%) at a very small cost.

**Do not ship yet, because:** end-to-end success is low in the default run (29%, half of it easy abstentions); the adapter does not improve abstention; and the more it is trained to cite, the more wrong answers reach the user with a valid citation (runs 2 and 3).

**Revise:**
1. Add a claim-support gate before delivery: every sentence of an answer must be supported by the text of the chunk it cites. Measure unsupported answers delivered again.
2. Use a held-out validation split of the training data to choose the number of epochs by behavior, not by training loss.
3. Make the abstention examples more varied; 8 near-copies of one answer were not enough and caused over-abstention.
4. Enlarge the evaluation set beyond 14 cases and read delivered answers by hand.

## Answers to the project questions

1. **Which held-out behaviors changed after loading the adapter?** In the default run: shorter, single-paragraph answers that end by themselves (style 50% to 86%), more required terms present (25% to 60%), and some cited answers (0% to 20%). Abstention decisions did not change (86% for both).
2. **Did the adapter improve evidence use, style, both, or neither?** Style clearly. Evidence use only partly: more correct facts, but still wrong on several cases even with the right chunk in the prompt. With longer training it also learned to copy and cite policy sentences without checking that they answer the question.
3. **Which retrieval errors limit both systems regardless of fine-tuning?** On answerable questions retrieval is not the limit (right source first in 10 of 10). The limit is near-domain unsupported questions, which score as high as correct matches, plus weak extra chunks (scores around 0.2 to 0.3 in the examples we looked at) that enter the prompt once the best chunk passes the threshold.
4. **Does the measured improvement justify adapter training and maintenance?** The cost is small (73 s of training, a 1.8 MB file), but in this setup the benefit is not yet reliable enough: the gains in style and relevance are real, while correctness and abstention are not. Not yet; revise first.
5. **What experiment would most reduce uncertainty?** Run the same benchmark with a larger base model (for example a 360M or 1.7B model), with and without the adapter. With a 135M model even the baseline barely reads its context, so the comparison is limited by model size. If the adapter's gains survive on a stronger baseline, the case for keeping it is much stronger; if they disappear, the case for reject becomes stronger. A claim-support gate (revise item 1) is the second most informative experiment.
