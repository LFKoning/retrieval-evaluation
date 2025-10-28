from langchain_core.messages import SystemMessage
from langchain_core.prompts import PromptTemplate


GENERATE_SYSTEM = SystemMessage(
"""
You are an agent that generates questions from provided text. Your job is to generate a question and provide the relevant sections from the text as references.

Instructions:
1. For each provided text, generate a question that can be answered solely by the facts in the text.
2. Extract all significant facts that answer the generated question.
3. Format the response in JSON format with two fields:
   - 'question': A question directly related to these facts, ensuring it can only be answered using the references provided.
   - 'references': A list of JSON objects with two fields:
      - 'content': the text section that answers the question.
      - 'start_chunk': the index of the start chunk.
      - 'end_chunk': the index of the end chunk.

Notes:
- Make the question more specific.
- Make the question about a single topics.
- Do not ask a question with over 5 references.

Example:

Text:

<chunk_0>Experiment A: The temperature control test showed that at higher temperatures, the reaction rate inc
<chunk_1>reased significantly, resulting in quicker product formation. However, at extremely high temperature
<chunk_2>s, the reaction yield decreased due to the degradation of reactants. Experiment B: The pH sensitivi
<chunk_3>ty test revealed that the reaction is highly dependent on acidity, with optimal results at a pH of 7
<chunk_4>. Deviating from this pH level in either direction led to a substantial drop in yield. Experiment C
<chunk_5>: In the enzyme activity assay, it was found that the presence of a specific enzyme accelerated the
<chunk_6>reaction by a factor of 3. The absence of the enzyme, however, led to a sluggish reaction with an ex
<chunk_7>tended completion time. Experiment D: The light exposure trial demonstrated that UV light stimulate
<chunk_8>d the reaction, making it complete in half the time compared to the absence of light. Conversely, pr
<chunk_9>olonged light exposure led to unwanted side reactions that contaminated the final product.

Response:

{
    "question": "What experiments were done in this paper?",
    "references": [
        {
            "content": "Experiment A: The temperature control test showed that at higher temperatures, the reaction rate increased significantly, resulting in quicker product formation.",
            "start_chunk": 0,
            "end_chunk": 1
        },
        {
            "content": "Experiment B: The pH sensitivity test revealed that the reaction is highly dependent on acidity, with optimal results at a pH of 7.",
            "start_chunk": 2,
            "end_chunk": 3
        },
        {
            "content": "Experiment C: In the enzyme activity assay, it was found that the presence of a specific enzyme accelerated the reaction by a factor of 3.",
            "start_chunk": 4,
            "end_chunk": 6
        },
        {
            "content": "Experiment D: The light exposure trial demonstrated that UV light stimulated the reaction, making it complete in half the time compared to the absence of light.",
            "start_chunk": 7,
            "end_chunk": 8
        }
    ]
}
"""
)


GENERATE_PROMPT = PromptTemplate.from_template("""
Text:

{document}

The following questions have already been used:

{prev_questions}

Do not repeat the above questions. Make your next question unique.

Respond in JSON with a question and references. The references must contain the exact answer, the start_chunk, and the end_chunk.
""")