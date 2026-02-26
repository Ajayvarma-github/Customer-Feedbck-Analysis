const feedbackEl = document.getElementById('feedback');
const analyzeBtn = document.getElementById('analyzeBtn');
const statusEl = document.getElementById('status');

const cleanedTextEl = document.getElementById('cleanedText');
const sentimentLabelEl = document.getElementById('sentimentLabel');
const sentimentScoresEl = document.getElementById('sentimentScores');

const keywordsEl = document.getElementById('keywords');
const topicsEl = document.getElementById('topics');
const aspectsEl = document.getElementById('aspects');

const insightSummaryEl = document.getElementById('insightSummary');
const strengthsEl = document.getElementById('strengths');
const issuesEl = document.getElementById('issues');
const actionsEl = document.getElementById('actions');

const sentimentPlotEl = document.getElementById('sentimentPlot');

const originalAnalyzeLabel = analyzeBtn.querySelector('.btnLabel')
  ? analyzeBtn.querySelector('.btnLabel').textContent
  : analyzeBtn.textContent;

function clearList(ul) {
  while (ul.firstChild) {
    ul.removeChild(ul.firstChild);
  }
}

function addListItem(ul, text) {
  const li = document.createElement('li');
  li.textContent = text;
  ul.appendChild(li);
}

function setStatus(text, isError = false) {
  if (!text) {
    statusEl.textContent = '';
    statusEl.classList.remove('show', 'ok', 'error');
    return;
  }

  statusEl.textContent = text;
  statusEl.classList.add('show');
  statusEl.classList.toggle('error', Boolean(isError));
  statusEl.classList.toggle('ok', !isError);
}

function renderTopics(topics) {
  if (!topics || topics.length === 0) {
    topicsEl.textContent = 'No topics identified (input too short or limited vocabulary).';
    return;
  }

  const lines = topics.map(t => `Topic ${t.topic}: ${t.top_words.join(', ')}`);
  topicsEl.textContent = lines.join('\n');
  topicsEl.style.whiteSpace = 'pre-wrap';
}

function renderAspects(aspects) {
  if (!aspects) {
    aspectsEl.textContent = '-';
    return;
  }

  const parts = [];
  Object.keys(aspects).forEach(name => {
    const data = aspects[name];
    if (!data.mentioned) {
      parts.push(`${name}: Not Mentioned`);
      return;
    }

    const evidence = (data.evidence || []).join(' | ');
    parts.push(`${name}: ${data.sentiment}${evidence ? ` (Evidence: ${evidence})` : ''}`);
  });

  aspectsEl.textContent = parts.join('\n');
  aspectsEl.style.whiteSpace = 'pre-wrap';
}

function renderBusinessInsights(insights) {
  if (!insights) {
    insightSummaryEl.textContent = '-';
    return;
  }

  insightSummaryEl.textContent = insights.summary || '-';

  clearList(strengthsEl);
  clearList(issuesEl);
  clearList(actionsEl);

  (insights.strengths || []).forEach(s => addListItem(strengthsEl, s));
  (insights.issues || []).forEach(i => addListItem(issuesEl, i));
  (insights.recommended_actions || []).forEach(a => addListItem(actionsEl, a));

  if ((insights.strengths || []).length === 0) addListItem(strengthsEl, 'No explicit strengths detected.');
  if ((insights.issues || []).length === 0) addListItem(issuesEl, 'No critical issues detected.');
  if ((insights.recommended_actions || []).length === 0) addListItem(actionsEl, 'No action items generated.');
}

async function analyzeFeedback() {
  const feedback = (feedbackEl.value || '').trim();
  if (!feedback) {
    setStatus('Please enter feedback text before analyzing.', true);
    return;
  }

  setStatus('Analyzing...');
  analyzeBtn.disabled = true;
  document.body.classList.add('isLoading');
  const labelEl = analyzeBtn.querySelector('.btnLabel');
  if (labelEl) labelEl.textContent = 'Analyzing';

  try {
    const resp = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ feedback })
    });

    const data = await resp.json();
    if (!resp.ok) {
      setStatus(data.error || 'Analysis failed.', true);
      return;
    }

    cleanedTextEl.textContent = data.cleaned_text || '-';

    sentimentLabelEl.textContent = data.sentiment?.label || '-';
    sentimentScoresEl.textContent = JSON.stringify(data.sentiment?.scores || {}, null, 2);

    clearList(keywordsEl);
    (data.keywords || []).forEach(k => addListItem(keywordsEl, `${k.keyword} (count: ${k.count})`));
    if ((data.keywords || []).length === 0) addListItem(keywordsEl, 'No keywords extracted.');

    renderTopics(data.topics);
    renderAspects(data.aspects);
    renderBusinessInsights(data.business_insights);

    if (data.sentiment_plot_base64) {
      sentimentPlotEl.src = `data:image/png;base64,${data.sentiment_plot_base64}`;
    } else {
      sentimentPlotEl.removeAttribute('src');
    }

    setStatus('Analysis complete.');
  } catch (err) {
    setStatus('Network or server error. Please try again.', true);
  } finally {
    analyzeBtn.disabled = false;
    document.body.classList.remove('isLoading');
    const labelElFinally = analyzeBtn.querySelector('.btnLabel');
    if (labelElFinally) labelElFinally.textContent = originalAnalyzeLabel;
  }
}

analyzeBtn.addEventListener('click', analyzeFeedback);
