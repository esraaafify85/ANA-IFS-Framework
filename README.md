# ANA: IFS-Inspired Software Framework for Emotion-Aware Interaction and Guided Self-Reflection

Code accompanying the article *An IFS-Inspired Software Framework for Multimodal Emotion-Aware Interaction and Guided Self-Reflection* (E. A. Afify and M. Elbishbeashy, MDPI *Information*, manuscript information-4692187).

| Folder | Contents |
|---|---|
| `app/` | ANA application: Flutter client and Python/Flask backend (`app/flask_server`). Includes the revised pre-response crisis check in `flask_server/agents.py` (function `precheck_crisis`). |
| `models/` | Training and preprocessing code for the text (CNN–BiLSTM), speech (PCA–KNN), facial-expression (CNN), hand-gesture (MLP) and questionnaire components, and the synthetic text generator. |
| `reeval/` | Scripts and result files for every experiment reported in the article. See `reeval/README.md`. |

Data: https://github.com/Mariam-Elbishbeashy/ANA-IFS-Data (questionnaire and text data are synthetic; speech, facial and gesture data are derived from public datasets).

Credentials (OpenAI API key, Firebase service account) are not included; supply your own to run the backend.

Original application and model code: Mariam Elbishbeashy, Aya Hisham, Laura Lucas and Mohamed Ihab (Misr International University), from https://github.com/Mariam-Elbishbeashy/ANA-AN_AI_Powered_Inner_Journey_App and https://github.com/Mariam-Elbishbeashy/ANA_AI_Models.

Note: the large 3D character models, animations and videos used by the Flutter client (`app/assets/models`, `app/assets/animations`, `app/assets/videos`) are not included here because of GitHub's web-upload size limits; they are available in the original application repository linked above.
