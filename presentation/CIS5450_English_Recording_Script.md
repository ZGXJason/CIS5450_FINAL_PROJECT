# CIS 5450 — English Recording Script

**Target:** 9:00 (540 seconds). All numbers use V4. Speaker labels are suggested roles, not confirmed names. Practice aloud; timing depends on delivery pace. Keep the speaker’s face visible and use your own voice.

## Slide 01 — Data & EDA (0:00–0:15, 15 sec)

**Recording cue:** Open on the title slide.

Our project studies how an e-commerce platform can identify orders at risk of late delivery. We focus on what the platform knows at payment approval, and on a limited customer-service budget rather than simply maximizing classification accuracy.

## Slide 02 — Data & EDA (0:15–0:45, 30 sec)

**Recording cue:** Point to payment approval, then the future timestamps.

The business problem is a ranking problem. Customer service cannot follow up on every order, so we assume it can review ten percent of orders. At payment approval, before carrier handover, the model assigns a risk score. We rank those orders and ask how many eventual late deliveries appear in the selected group. An order is late if its actual delivery calendar date is after the promised date. The delivery outcome is used only as a label, never as a prediction input.

## Slide 03 — Data & EDA (0:45–1:15, 30 sec)

**Recording cue:** Follow the three tables into the final cohort.

We use the public Brazilian e-commerce dataset from Olist. We aggregate the order-item table to one row per order and join it with orders and customers. We retain delivered orders with valid timestamps and carrier handover after payment approval. This produces ninety-five thousand one hundred and four orders, twenty-two columns, and no duplicate order identifiers or missing values in the cleaned cohort. Importantly, this is a retrospective delivered-order cohort, not every order that would arrive in a live system.

## Slide 04 — Data & EDA (1:15–1:40, 25 sec)

**Recording cue:** Emphasize the all-on-time accuracy trap and small multi-seller cohort.

Our first EDA finding is severe class imbalance. Only six point eight four percent of orders arrive late. Predicting every order on time would achieve over ninety-three percent accuracy while finding none of the late orders. The second finding is counterintuitive: multi-seller orders have much lower observed delay rates than single-seller orders, although multi-seller orders represent a small group. These findings motivate capacity-based metrics and formal hypothesis testing.

## Slide 05 — Data & EDA (1:40–2:15, 35 sec)

**Recording cue:** Read left to right: across-state scatter, then within-state lines.

Geography changes how we interpret the promised delivery window. Across states, regions with longer median promises tend to have higher late rates. Within the three largest destination states, however, longer promises correspond to lower observed risk. This is a Simpson-like reversal: a promise may reflect destination risk while also providing additional time buffer. We therefore compare orders with their regional context and allow the model to learn interactions, rather than assuming that a longer promised window always means higher risk.

## Slide 06 — Data & EDA (2:15–2:45, 30 sec)

**Recording cue:** Point to November 2017 and March 2018.

We also see substantial variation over time. Late rates rise to twelve point four percent in November twenty-seventeen, and reach eighteen point nine seven percent in March twenty-eighteen. A random split would mix these different operating conditions. Instead, we use chronological development and evaluation. These EDA observations describe the entire historical cohort, including the later holdout, so they are exploratory rather than independent confirmation. I will now hand over to our hypothesis-testing section.

## Slide 07 — Hypothesis testing (2:45–3:30, 45 sec)

**Recording cue:** Pause briefly on both confidence intervals.

We formally investigate two associations identified during EDA. The first compares multi-seller with single-seller orders. The observed late-rate difference is negative five point eight seven percentage points. The second compares freight above and below the median of seventeen reais and sixteen centavos. High-freight orders have a two point one eight percentage point higher late rate. We use ten thousand permutation simulations, within-group bootstrap intervals, exact p-values, and Holm correction for the two primary tests. Both differences remain statistically detectable after correction. However, statistical significance does not imply causality, and the multi-seller group is relatively small.

## Slide 08 — Hypothesis testing (3:30–4:05, 35 sec)

**Recording cue:** Follow the adjusted estimates to the state-only result.

Next, we investigate whether the freight relationship changes after controlling for observed context. The raw difference of two point one eight percentage points shrinks to zero point two six when we compare within destination states; the interval includes zero. Conditioning jointly on state and the promised window yields a positive difference of about one percentage point. The multi-seller association also stays negative across our reported stratifications. These are observational sensitivity analyses. They motivate using freight, geography, and the delivery promise together in prediction, rather than interpreting freight alone as a causal risk factor.

## Slide 09 — Modeling (4:05–4:50, 45 sec)

**Recording cue:** Point to the prediction cutoff; only earlier known outcomes enter history.

For modeling, we construct features that would be observable at payment approval. In addition to static order information, we create twenty-eight historical signals across customer state, seller, ZIP prefix, and seller-state combinations. These include long-run and recent late rates, historical delivery duration, support counts, and delivery buffer. We smooth sparse histories toward a fixed prior. An outcome becomes usable only when delivery occurs or the promised date has expired, whichever comes first; delivery duration itself requires completion. Training and historical updates use the appropriate time boundaries. We retain the original chronological validation and test periods, but earlier exploration and some immature validation labels limit prospective interpretation.

## Slide 10 — Modeling (4:50–5:55, 65 sec)

**Recording cue:** The feature bars reveal automatically in the animated PPT. Wait for the final layer; static PDF shows all four.

We compare three models. Logistic regression is our interpretable static baseline. CatBoost adds nonlinear interactions, categorical identities, and historical features. The stacking ensemble combines the two base scores through a logistic meta-learner trained on chronological out-of-fold predictions; six expanding-window blocks provide thirty-seven thousand seven hundred forty eligible records. We tune using recall at the ten percent review budget and average precision as a tie-breaker. In our reproducibility run, we preserve the original selected configurations and report all rerun candidates. The CatBoost ablation shows a progression from twenty-nine percent recall using basic features to thirty point six with expanded static features, thirty-three point two with frozen history, and thirty-four point three with sequential history. That is a five point three percentage point validation improvement within this model family. The gains do not guarantee transfer to future orders. Class-weight and resampling comparisons also motivate keeping the original unresampled final configuration.

## Slide 11 — Evaluation (5:55–6:45, 50 sec)

**Recording cue:** Compare test vs. validation; then show equal workload and random reference.

We now evaluate fixed models on fourteen thousand two hundred sixty-six later orders, including six hundred sixteen actual delays. At the same workload of fourteen hundred twenty-seven reviews, logistic regression finds one hundred thirteen, CatBoost finds one hundred thirty-five, and stacking finds one hundred thirty-seven. Stacking reaches twenty-two point two four percent recall and two point two two times the expected random detection rate. Its precision is only nine point six percent, and it finds just two more delays than CatBoost. All paired week-block bootstrap intervals for differences include zero. The more complex models show promising observed gains, but we cannot claim statistically conclusive superiority.

## Slide 12 — Evaluation (6:45–7:20, 35 sec)

**Recording cue:** Highlight the two largest shifts and note the post-test history comparison.

All models deteriorate between validation and the later test period. We observe changes in the input distributions: the median promised window drops from twenty-four to eighteen days, and its Kolmogorov–Smirnov distance is zero point two five eight. The dynamic-history policy also reverses its effect: in the test sensitivity analysis, frozen CatBoost history reaches twenty-seven point four percent recall versus twenty-one point nine for sequential history. These diagnostics are not a reason to tune on the same test set, and they do not establish the cause of the decline.

## Slide 13 — Evaluation (7:20–7:55, 35 sec)

**Recording cue:** Compare global/daily/weekly within the same model.

The original global ranking assumes all test orders are available together, which is unrealistic for day-to-day customer service. We therefore compare daily and weekly batch rankings at the identical total review workload. For stacking, global ranking finds one hundred thirty-seven delays; daily ranking finds one hundred twenty-two; weekly ranking finds one hundred twenty-seven. All three models capture fewer delays under local batch constraints. The equal-workload quotas use retrospective batch volumes, so this is still an offline operational comparison rather than a real-time deployment simulation.

## Slide 14 — Evaluation (7:55–8:35, 40 sec)

**Recording cue:** The bars reveal daily then weekly automatically. Focus on green (unshipped) versus amber (already shipped).

The most important operational insight comes from shipment timing. Weekly stacking review finds one hundred twenty-seven late orders, five more than daily review. But at the end of each review batch, only sixty-nine of the weekly detections remain unshipped, versus ninety-five under daily review. Daily review therefore preserves twenty-six additional potential pre-shipment intervention opportunities at identical workload. The same directional result holds for logistic regression and CatBoost. This illustrates why higher offline recall does not necessarily produce a better business policy. These are opportunities to intervene, not evidence that outreach prevents delays.

## Slide 15 — Evaluation (8:35–9:00, 25 sec)

**Recording cue:** Close with the proposed pilot and limitations.

In conclusion, regional context and historical features add useful ranking signals, but temporal instability and limited precision constrain their value. We recommend a prospective pilot of a daily or immediate review queue, comparing the simpler model and advanced candidates at a predefined budget. Future work should use mature validation labels, fresh holdout periods, better logistics data, and actual intervention outcomes. Thank you.

## Rehearsal checklist

- Verify the animated PowerPoint in slideshow mode (slides 10 and 14). Use the static PDF or interactive HTML if GIF playback is unavailable.
- Keep the entire recording between 8 and 10 minutes. Use real voices and visible speaker faces.
- Do not claim that the test set is pristine, that stacking is statistically superior, or that detected delays are prevented.
- Confirm team names and hand-offs before recording.
