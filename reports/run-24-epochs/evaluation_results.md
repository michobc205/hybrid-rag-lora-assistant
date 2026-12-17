## Configuration

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (revision: default)
- Retrieval: Qdrant local (in-memory), paragraph chunks, top_k=3, min_score=0.3
- Base model: `HuggingFaceTB/SmolLM2-135M-Instruct` (revision: default (latest at download time))
- Generation: greedy decoding, max_new_tokens=80, max sequence length 256
- Adapter: LoRA r=8, alpha=16, dropout=0.05, targets ['q_proj', 'v_proj']
- Training: 24 epochs, lr 0.0002, seed 42, batch 4, 16 examples, 219.5 s
- Trainable parameters: 460,800 of 134,975,808
- Loss per epoch: [1.8432, 1.807, 1.7009, 1.6112, 1.5231, 1.4411, 1.3794, 1.3153, 1.2497, 1.2016, 1.1211, 1.0208, 1.0032, 0.9566, 0.8986, 0.8189, 0.7997, 0.737, 0.671, 0.6294, 0.6058, 0.5431, 0.5087, 0.4375]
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
| Relevance: required-term coverage (answerable) | 10% | 25% | 75% |
| Faithfulness: valid-citation rate (answerable) | 0% | 0% | 80% |
| Forbidden claims (cases) | 0 | 0 | 0 |
| Style compliance (14 cases) | 43% | 50% | 100% |
| Supported vs unsupported decision accuracy | 71% | 86% | 86% |
| Unsupported questions answered (delivered) | 0 | 0 | 2 |
| End-to-end success | 0% | 14% | 57% |
| Mean latency per answer (s) | 1.38 | 1.86 | 1.40 |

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
| eval-refund-ticket | rag-lora | answered | 0.50 | - | True | Yes, the digital workshop is fully refunded within the 12-hour window. The purchase is outside the refund wind |
| eval-duplicate-payment | rag-lora | answered | 1.00 | - | True | Collect the invoice number and both payment references to ensure the correct request. [refunds] |
| eval-authenticator | rag-lora | answered | 1.00 | - | True | Ask for the registered email address and send a secure recovery link. If the customer lost access to an authen |
| eval-passport | rag-lora | rejected | 0.50 | - | True | Never use the password, one-time passcode, recovery code, or full card numbers to access an authenticator. Ask |
| eval-packed-address | rag-lora | answered | 1.00 | - | True | No, the standard shipping takes three to five business days before the warehouse packs the order. After packin |
| eval-standard-shipping | rag-lora | answered | 1.00 | - | True | Standard shipping usually takes three to five business days. Express shipping usually takes one to two busines |
| eval-annual-refund | rag-lora | answered | 1.00 | - | True | No, an annual subscription cannot receive a partial refund after the 30-day refund window. The plan must be fu |
| eval-pause | rag-lora | rejected | 0.00 | - | True | The pause begins on the date selected by the customer. |
| eval-outage-updates | rag-lora | answered | 1.00 | - | True | Publish status updates at least every 30 minutes until recovery. Direct customers to the public status page fo |
| eval-log-secrets | rag-lora | answered | 0.50 | - | True | No, should not include authentication tokens. [incidents] |
| eval-bank-chargeback | rag-lora | answered | - | - | True | The standard purchase is refundable within 30 calendar days when the customer provides the order ID. The annua |
| eval-shipping-compensation | rag-lora | answered | - | - | True | Standard purchases are refundable within 30 calendar days when the customer provides the order ID. Approved re |
| eval-cafeteria | rag-lora | abstained | - | - | True | The approved material is insufficient. Escalate for manual review. |
| eval-bicycle | rag-lora | abstained | - | - | True | The approved material is insufficient. Escalate for manual review. |
