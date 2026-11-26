# Jury Defense

## Why use spatial telemetry?

The wrapper already provides normalized geometry around the player. A circular convolution
shares weights across neighboring rays and keeps the index-63 to index-0 seam continuous.
Flattening before projection retains direction, so forward openings can influence different
buttons from rear openings. The model skips RGB and depth to keep compute small. The trade-off
is that the wrapper's ray and entity categories omit visual details and can miss cues.

## How does it handle enemies and memory?

A shared MLP encodes each visible entity, combining its class, relative range, bearing and
velocity. An attention query derived from geometry and vitals pools real entities. The mask
excludes padding and returns a zero summary when nothing is visible. Pooling is cheap but
compresses multiple entities into one vector and can lose fine detail.

A 96-unit GRU combines the current encoding with previous buttons and prior hidden state.
Its weights are trained on contiguous sequences. It can retain cues such as a recently
seen door, but a hidden vector is not a verified map and can forget long dependencies.
We need budget-matched ablations to quantify the contribution of recurrence and attention.

## Why factorized PPO?

Three categorical heads select forward/back, strafe and turning. Each supports neutral and
excludes contradictory presses on the same axis. Three binary heads select attack, use and
weapon change. All selections come from trained logits. The representation permits using a
door while moving or firing while strafing, but the heads are conditionally independent given
the latent state. PPO can reuse data for several epochs with a clipped objective. GAE
bootstraps timeouts using the latest available observation and ends the trace at every reset.

## Why reward spatial novelty?

The training wrapper exposes ground-truth position, allowing a per-episode bonus for
first visits to 64-unit cells. Rotation cannot create new cells. Capping and annealing the
bonus limits its influence, and door clearances count once per episode. Dense feedback
helps exploration before the agent learns how to exit. Grid coverage is an approximation
that can become saturated and is never part of the deployed observation.

## How was generalization checked?

Disjoint generation seeds produce training, checkpoint-selection and final-test maps.
The final test measures transfer within this generator family. Hidden or independently
authored levels can have different geometry and progression structure. The local proxy
weights exit most heavily and includes progression, exploration, combat and damage.
The organizer's score is private, so use the reported local benchmark as measured.

The shipped checkpoint combines fixed weights on two learned output distributions
at the logit level. The recurrent member contributes 25% and the feedforward
member 75%. This scored 35.56 on the development proxy, the strongest candidate
with memory. The feedforward-only control scored 37.88. With one seed per training
variant and adaptive curriculum timing, we cannot attribute a causal advantage to either model.

## Hinglish Walkthrough

- **Rays:** Player ke aas-paas 64 directions mein distance aur hit ka type milta hai.
  Conv layer nearby rays ko saath dekh kar wall, gap aur door ka pattern seekhti hai.
- **Attention:** Jo enemies aur items abhi dikh rahe hain, unke features ko model weight
  deta hai. Khali slots ko mask karte hain, isliye padding decision ko confuse nahi karti.
- **Memory:** GRU pichhle steps ka chhota summary rakhta hai. Naya map shuru hote hi summary
  zero ho jaati hai. Ye memory hai, exact map ka reconstruction nahi.
- **PPO:** Agent game mein actions try karta hai. Rewards se update hota hai, aur clipping
  ek update mein policy ko bahut zyada badalne se rokti hai.
- **Exploration:** Training mein pehli baar nayi area cell visit karne par bonus milta hai.
  Sirf ghoomne se nayi cell nahi milti. Evaluation mein decisions trained model se aate hain.
- **Results:** Test layouts training mein nahi the, lekin same generator family se aaye.
  Hidden leaderboard ka score alag hai.
