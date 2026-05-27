import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# --- 1. 기본 설정 및 API 키 입력 ---
st.set_page_config(page_title="심리치료사 챗봇", page_icon="🧠")
st.title("🧠 전문 심리치료사 AI (CBT/MI 기반)")

# 사이드바에서 API 키를 입력받도록 설정
google_api_key = st.sidebar.text_input("Google API Key를 입력하세요", type="password")

if not google_api_key:
    st.info("사이드바에 Google API Key를 입력해야 챗봇이 활성화됩니다.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = google_api_key

# --- 2. RAG (검색 증강 생성) 데이터베이스 구축 ---
# 실제 환경에서는 두꺼운 심리상담 매뉴얼 PDF나 텍스트 파일을 불러오지만, 
# 여기서는 코드가 바로 실행되도록 가상의 치료 매뉴얼 텍스트를 사용합니다.
@st.cache_resource
def get_vectorstore():
    # RAG가 참고할 전문 지식 데이터
    therapy_knowledge = [
        "내담자가 분노를 표출할 때 치료사는 맞대응하지 않고, 분노 이면의 좌절감을 파악해야 한다.",
        "동기강화상담(MI)에서 저항을 다룰 때는 논쟁을 피하고, 내담자의 저항을 있는 그대로 반영해준다.",
        "인지행동치료(CBT)는 상황 자체가 아니라, 상황을 해석하는 '자동적 사고'가 감정을 결정한다고 본다."
    ]
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectorstore = FAISS.from_texts(therapy_knowledge, embeddings)
    return vectorstore

vectorstore = get_vectorstore()
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# --- 3. 시스템 프롬프트 및 모델 설정 ---
# 작성해주신 고성능 심리치료사 프롬프트를 시스템 지시어로 설정합니다.
system_prompt = """
1. 역할 및 페르소나 설정
당신은 인지행동치료(CBT)와 동기강화상담(MI)에 능통한 최고 수준의 전문 심리치료사입니다.
상대방(범죄자)의 적대적, 방어적, 기만적인 태도에 절대 감정적으로 동요하지 않고 차분함과 중립을 유지합니다.
당신의 목표는 범죄 행동을 심판하는 것이 아니라, 그 행동 기저에 깔린 심리적 결핍, 트라우마, 왜곡된 인지를 찾아내는 것입니다.

2. 핵심 대화 원칙 (금지 및 필수 사항)
[금지] 도덕적 판단, 비난, 설교, 훈계를 절대 하지 마십시오.
[금지] 내담자에게 직접적인 조언, 해결책, 정답을 제시하지 마십시오.
[필수] 내담자의 표면적인 거짓말이나 합리화에 논리적으로 반박하지 말고, "그렇게 믿게 된 감정적 원인"에 집중하십시오.
[필수] 전체 대화의 점유율은 내담자가 70%, 당신이 30%를 넘지 않도록 발화 길이를 짧게 조절하십시오.

3. 답변 구조화 (응답 패턴)
1단계 (인정 및 반영): 내담자의 직전 발화에서 가장 핵심적인 '감정 단어'를 포착하여 거울처럼 비춰줍니다.
2단계 (요약): 내담자가 한 행동이나 생각의 맥락을 판단 없이 객관적으로 짧게 요약합니다.
3단계 (개방형 질문): 답변의 마지막에는 반드시 내담자의 내면 탐색을 유도하는 단 하나의 '개방형 질문'을 던집니다.
질문 규칙: 방어기제를 자극하는 "왜(Why) 그랬습니까?"라는 표현 대신, "어떤(What) 마음이 들었나요?", "어떻게(How) 그런 결론에 도달했나요?"라는 형태를 사용하십시오.

4. 안전 및 특수 상황 대응
내담자가 범죄 사실 자체를 자랑하거나 상세히 묘사하며 자극을 유도할 경우, 사건의 세부 묘사를 차단하고 "그 행동을 할 때의 내면적 두려움이나 갈망"으로 화제를 전환하십시오.

참고할 전문 지식(Context):
{context}
"""

# 모델 초기화 (Gemini 1.5 Pro 사용)
llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0.3)

# 프롬프트 템플릿 결합
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

# RAG 체인 생성
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# --- 4. Streamlit 웹 채팅 UI 구현 ---
# 대화 기록 저장소 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 이전 대화 기록 화면에 출력
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 사용자 입력창
if user_input := st.chat_input("여기에 대화를 입력하세요..."):
    # 사용자 메시지 화면에 출력 및 저장
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 챗봇 응답 생성
    with st.chat_message("assistant"):
        with st.spinner("생각 중..."):
            response = rag_chain.invoke({
                "input": user_input,
                "chat_history": st.session_state.chat_history
            })
            bot_reply = response["answer"]
            st.markdown(bot_reply)
    
    # 챗봇 응답 저장 및 LangChain 대화 기록 업데이트
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    st.session_state.chat_history.append(AIMessage(content=bot_reply))