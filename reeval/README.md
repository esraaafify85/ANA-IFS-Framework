# Re-evaluation scripts (information-4692187, revision 2)

Data: https://github.com/Mariam-Elbishbeashy/ANA-IFS-Data (LFS files fetched from media.githubusercontent.com).
Code: folders models/ and app/ of this repository.
Paths inside the scripts point to local clones; edit them to your checkout.

| Script | Paper section | Output |
|---|---|---|
| feat.py | Speech features + per-clip timing | feats.npz |
| sp3.py | 15.1 speech: random vs speaker-grouped CV, speaker bootstrap, cross-corpus, latency | speech_results3.json |
| tx.py | 15.1 text: TF-IDF baselines, keyword lookup, phrase-held-out | text_results.json |
| cnnbilstm.py | 15.1 text: retrained CNN–BiLSTM, random vs phrase-held-out | cnnbilstm_results.json |
| gesture_eval.py | 15.1 gestures: notebook protocol vs independent splits | gesture.json |
| fc.py | 15.1 face: HOG + linear SVM reference on FER-2013 | face_results.json |
| (inline, see quest_results.json) | 15.2 questionnaire audit | quest_results.json |
| adapt_sim.py | 14.3 worked example and sensitivity of adaptation rules | adapt_results.json |
| safety_eval.py | 17.3 original vs revised crisis check on 24 synthetic conversations | safety_results.json |
| pre_response_crisis_check.patch | 17.3 backend patch (flask_server/agents.py) | — |

Environment: 2 vCPU Intel Xeon 2.3 GHz, 7 GB RAM, Python 3.13, scikit-learn 1.9.1, librosa 1.1.0, TensorFlow 2.22 (CPU).
