# AI Use Disclosure — draft to review before submission

**Tool/version:** OpenAI ChatGPT, GPT-6.2 (December 6, 2026).

**Actual user prompt (excerpt):** “按照要求和反馈改进” (Improve according to the requirements and feedback), accompanied by instructor feedback, final-project requirements, original Streamlit code and a PDF of the midterm app.

**AI assistance:** ChatGPT reviewed the supplied midterm files, proposed a CDC PLACES county-level extension, verified the public source and methodology pages, and drafted the data acquisition, preparation, regression and clustering code, Streamlit application, notebook, README, report and this disclosure. It also drafted a separate repair of the original classification app. The AI-generated portions are substantial and must not be represented as independently written by the student.

**Validation performed by AI:** source links were checked; the runtime could not download the official CDC CSV because network DNS was unavailable. See the project delivery notes for actual code checks. No official-data model scores were established by the AI.

**Student validation and personal contribution — fill in only after actually doing the work:**
- I independently checked [county names, FIPS, and measures] against [CDC links / values].
- I ran [notebook / Streamlit] using [source file, date, environment versions] and verified [specific numbers / charts / errors].
- I independently chose or modified [specific features, sensitivity analysis, validation or UI workflow], because [reason].
- I checked the AI implementation by [specific manual calculation or comparison, including findings].
- I independently interpreted [actual result and limitation] and revised [specific section or code].

Record additional actual prompts and edits here. Do not claim checks or contributions that have not occurred. Follow the course policy on permitted AI assistance.

**Additional AI-side checks:** Python syntax compilation and synthetic smoke tests of the county analysis passed. The actual Streamlit UI was not run because Streamlit was unavailable. The original patient CSV and the official CDC snapshot were not available for empirical validation. See `TEST_NOTES.md`.

## Subsequent assistance and documented student activity

Additional actual prompts: “之后怎么做” (what to do next); “解释下我发你的截图都什么意思” (explain my screenshots); “Training: 2,474 counties; holdout: 482 counties.为什么” (why this split); “帮我生成一份可以提交GitHub的文件夹” (prepare a GitHub submission folder). The student also supplied a traceback, after which ChatGPT corrected the county identifier filtering, and provided screenshots showing successful local analysis and all five app views. ChatGPT interpreted these results, updated the report and assembled the repository. This establishes local execution, not independent implementation or proof of all validation claims. The student must complete the personal contribution and verification items above.
