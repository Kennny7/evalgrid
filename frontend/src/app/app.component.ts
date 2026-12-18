import { CommonModule } from '@angular/common';
import { Component, OnInit } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { ApiService, AuthUser } from './api.service';

type TabKey = 'overview' | 'evaluate' | 'ab' | 'datasets' | 'drift' | 'system';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
})
export class AppComponent implements OnInit {
  tabs: { key: TabKey; label: string }[] = [
    { key: 'overview', label: 'Overview' },
    { key: 'evaluate', label: 'Evaluate Playground' },
    { key: 'ab', label: 'A/B Regression Lab' },
    { key: 'datasets', label: 'Golden Datasets' },
    { key: 'drift', label: 'Streams & Drift Alerts' },
    { key: 'system', label: 'LLM Tuner & Logs' },
  ];

  activeTab: TabKey = 'overview';
  user: AuthUser | null = null;
  authMode: 'login' | 'register' = 'login';
  authEmail = 'admin@evalgrid.local';
  authPassword = 'EvalGridAdmin!2026';
  authName = '';
  authError = '';
  authBusy = false;

  toast = '';
  errorBanner = '';
  loading = false;

  summary: any = null;
  timeseries: any[] = [];
  evaluations: any[] = [];
  datasets: any[] = [];
  selectedDatasetId = 'ds-squad-rag';
  datasetCases: any[] = [];
  abRuns: any[] = [];
  activeABRun: any = null;
  driftStatus: any = null;
  driftAlerts: any[] = [];
  queueStatus: any = null;
  llmStatus: any = null;
  llmModels: any[] = [];
  integrations: any = null;
  logs: any[] = [];
  logEventFilter = '';
  logLevelFilter = '';

  // Evaluate form
  evalForm = {
    prompt: 'Which NFL team represented the AFC at Super Bowl 50?',
    contextsText: 'Super Bowl 50 was played in Santa Clara, California. The AFC champion Denver Broncos defeated the NFC champion Carolina Panthers 24-10.',
    response: 'The Denver Broncos represented the AFC and defeated the Carolina Panthers 24-10.',
    expected_answer: 'Denver Broncos',
    expected_schema_text: '',
    model_name: 'Gemma-4-26B-A4B',
    ttft_ms: 112,
    total_latency_ms: 385,
    use_llm_judge: false,
    model_override: '',
  };
  evalResult: any = null;
  evalBusy = false;

  // A/B form
  abForm = {
    dataset_id: 'ds-squad-rag',
    execution_mode: 'simulated',
    variant_a_name: 'Baseline Prompt (Noisy)',
    variant_b_name: 'Grounded Prompt (Strict)',
    variant_a_model: 'baseline_verbose_noisy',
    variant_b_model: 'grounded_concise',
    max_cases: 8,
  };
  abBusy = false;

  // New golden case form
  caseForm = {
    prompt: '',
    context: '',
    expected_answer: '',
  };

  // LLM config override form
  llmForm = {
    base_url: '',
    model: '',
    token_mode: 'unlimited',
    max_tokens: 0,
  };

  // Live traffic ingest form
  trafficForm = {
    prompt: 'What is the SLA target for checkout-api?',
    contextsText: 'checkout-api maintains a 99.95% monthly uptime SLA with p95 latency under 180 ms.',
    response: 'checkout-api targets 99.95% monthly uptime with p95 latency under 180 ms.',
    expected_answer: '99.95% monthly uptime with p95 latency under 180 ms',
    model_name: 'prod-llm-v1',
    ttft_ms: 95,
    total_latency_ms: 340,
  };

  constructor(private api: ApiService) {}

  ngOnInit(): void {
    this.user = this.api.getStoredUser();
    if (this.user && this.api.getToken()) {
      this.refreshAll();
    }
  }

  private notify(msg: string): void {
    this.toast = msg;
    this.errorBanner = '';
    setTimeout(() => {
      if (this.toast === msg) this.toast = '';
    }, 4500);
  }

  private handleError(err: any): void {
    this.errorBanner = err?.message ? String(err.message) : 'Unexpected request error.';
  }

  async submitAuth(): Promise<void> {
    this.authError = '';
    this.authBusy = true;
    try {
      const res =
        this.authMode === 'login'
          ? await this.api.login(this.authEmail.trim(), this.authPassword)
          : await this.api.register(this.authEmail.trim(), this.authName.trim(), this.authPassword);
      this.api.setSession(res.access_token, res.user);
      this.user = res.user;
      this.notify(`Signed in as ${res.user.email} (${res.user.role}).`);
      await this.refreshAll();
    } catch (err: any) {
      this.authError = err?.message || 'Authentication failed.';
    } finally {
      this.authBusy = false;
    }
  }

  fillDemoCredentials(role: 'admin' | 'viewer'): void {
    this.authMode = 'login';
    if (role === 'admin') {
      this.authEmail = 'admin@evalgrid.local';
      this.authPassword = 'EvalGridAdmin!2026';
    } else {
      this.authEmail = 'demo@evalgrid.local';
      this.authPassword = 'EvalGridDemo!2026';
    }
  }

  signOut(): void {
    this.api.clearSession();
    this.user = null;
    this.summary = null;
    this.notify('Signed out.');
  }

  selectTab(key: TabKey): void {
    this.activeTab = key;
    if (key === 'datasets' && this.selectedDatasetId) {
      this.loadCases(this.selectedDatasetId);
    }
    if (key === 'system') {
      this.refreshLogs();
    }
  }

  onTabKeydown(event: KeyboardEvent, idx: number): void {
    let next = idx;
    if (event.key === 'ArrowRight') next = (idx + 1) % this.tabs.length;
    else if (event.key === 'ArrowLeft') next = (idx - 1 + this.tabs.length) % this.tabs.length;
    else return;
    event.preventDefault();
    this.selectTab(this.tabs[next].key);
    const el = document.getElementById(`tab-${this.tabs[next].key}`);
    el?.focus();
  }

  async refreshAll(): Promise<void> {
    this.loading = true;
    try {
      const [sum, ts, evs, ds, ab, dStat, dAlerts, qStat, llmSt, llmMods, ints] = await Promise.all([
        this.api.getSummary(),
        this.api.getTimeseries(),
        this.api.getEvaluations(30),
        this.api.listDatasets(),
        this.api.listABRuns(),
        this.api.getDriftStatus(),
        this.api.listDriftAlerts(),
        this.api.getQueueStatus(),
        this.api.getLLMStatus(),
        this.api.getLLMModels(),
        this.api.getIntegrations(),
      ]);
      this.summary = sum;
      this.timeseries = ts.points || [];
      this.evaluations = evs.items || [];
      this.datasets = ds.items || [];
      this.abRuns = ab.items || [];
      if (!this.activeABRun && this.abRuns.length > 0) this.activeABRun = this.abRuns[0];
      this.driftStatus = dStat;
      this.driftAlerts = dAlerts.items || [];
      this.queueStatus = qStat;
      this.llmStatus = llmSt;
      this.llmModels = llmMods.models || [];
      this.integrations = ints;
      if (llmSt?.profile) {
        this.llmForm.base_url = llmSt.profile.active_base_url || '';
        this.llmForm.model = llmSt.profile.active_model || '';
        this.llmForm.token_mode = llmSt.profile.token_mode || 'unlimited';
      }
      if (this.datasets.length > 0) {
        if (!this.datasets.some((d) => d.id === this.selectedDatasetId)) {
          this.selectedDatasetId = this.datasets[0].id;
        }
        await this.loadCases(this.selectedDatasetId);
      }
      await this.refreshLogs();
    } catch (err) {
      this.handleError(err);
    } finally {
      this.loading = false;
    }
  }

  async refreshLogs(): Promise<void> {
    try {
      const res = await this.api.getLogs(this.logEventFilter, this.logLevelFilter);
      this.logs = res.items || [];
    } catch (err) {
      this.handleError(err);
    }
  }

  async loadCases(datasetId: string): Promise<void> {
    this.selectedDatasetId = datasetId;
    try {
      const res = await this.api.listCases(datasetId);
      this.datasetCases = res.items || [];
    } catch (err) {
      this.handleError(err);
    }
  }

  async runManualEval(): Promise<void> {
    this.evalBusy = true;
    this.evalResult = null;
    try {
      let schemaObj: any = null;
      if (this.evalForm.expected_schema_text.trim()) {
        schemaObj = JSON.parse(this.evalForm.expected_schema_text);
      }
      const contexts = this.evalForm.contextsText
        .split('\n---\n')
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await this.api.evaluate({
        prompt: this.evalForm.prompt,
        response: this.evalForm.response,
        contexts,
        expected_answer: this.evalForm.expected_answer,
        expected_schema: schemaObj,
        model_name: this.evalForm.model_name,
        ttft_ms: Number(this.evalForm.ttft_ms) || 0,
        total_latency_ms: Number(this.evalForm.total_latency_ms) || 0,
        use_llm_judge: this.evalForm.use_llm_judge,
      });
      this.evalResult = res;
      this.notify(`Evaluation ${res.id} scored ${(res.overall_score * 100).toFixed(1)}%.`);
      await this.refreshAll();
    } catch (err) {
      this.handleError(err);
    } finally {
      this.evalBusy = false;
    }
  }

  async runLiveGenerateEval(): Promise<void> {
    this.evalBusy = true;
    this.evalResult = null;
    try {
      const contexts = this.evalForm.contextsText
        .split('\n---\n')
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await this.api.liveGenerateEvaluate({
        prompt: this.evalForm.prompt,
        contexts,
        expected_answer: this.evalForm.expected_answer,
        model_override: this.evalForm.model_override || null,
        use_llm_judge: this.evalForm.use_llm_judge,
        stream: true,
      });
      this.evalResult = res.evaluation;
      this.evalForm.response = res.evaluation.response;
      this.notify(
        `Live model ${res.generation.model_used} responded in ${res.evaluation.total_latency_ms} ms (TTFT ${res.evaluation.ttft_ms} ms).`
      );
      await this.refreshAll();
    } catch (err) {
      this.handleError(err);
    } finally {
      this.evalBusy = false;
    }
  }

  async runABTest(): Promise<void> {
    this.abBusy = true;
    try {
      const run = await this.api.runAB({
        ...this.abForm,
        max_cases: Number(this.abForm.max_cases) || 8,
      });
      this.activeABRun = run;
      this.notify(`A/B run ${run.id} completed: ${run.recommendation} (p=${run.p_value}).`);
      await this.refreshAll();
    } catch (err) {
      this.handleError(err);
    } finally {
      this.abBusy = false;
    }
  }

  async triggerSeed(force = false): Promise<void> {
    try {
      const res = await this.api.seedDatasets(force);
      this.notify(`Seeded ${res.datasets} datasets (${res.cases} golden cases).`);
      await this.refreshAll();
    } catch (err) {
      this.handleError(err);
    }
  }

  async triggerSyntheticGen(): Promise<void> {
    try {
      const res = await this.api.generateSynthetic({ max_cases: 5, score_threshold: 0.78, use_llm: true });
      this.notify(`Generated ${res.created_count} synthetic cases (skipped ${res.skipped_duplicates} duplicates).`);
      await this.refreshAll();
    } catch (err) {
      this.handleError(err);
    }
  }

  async submitNewCase(): Promise<void> {
    if (!this.caseForm.prompt.trim()) return;
    try {
      await this.api.createCase(this.selectedDatasetId, {
        prompt: this.caseForm.prompt,
        contexts: this.caseForm.context ? [this.caseForm.context] : [],
        expected_answer: this.caseForm.expected_answer,
        tags: ['manual-ui'],
      });
      this.caseForm = { prompt: '', context: '', expected_answer: '' };
      this.notify('Added new golden case and indexed vector.');
      await this.loadCases(this.selectedDatasetId);
    } catch (err) {
      this.handleError(err);
    }
  }

  async ingestOneTraffic(): Promise<void> {
    try {
      const res = await this.api.ingestTraffic({
        prompt: this.trafficForm.prompt,
        response: this.trafficForm.response,
        contexts: [this.trafficForm.contextsText],
        expected_answer: this.trafficForm.expected_answer,
        model_name: this.trafficForm.model_name,
        ttft_ms: Number(this.trafficForm.ttft_ms) || 95,
        total_latency_ms: Number(this.trafficForm.total_latency_ms) || 340,
      });
      this.notify(`Enqueued async message ${res.message_id} into ${res.queue_backend}.`);
      setTimeout(() => this.refreshAll(), 900);
    } catch (err) {
      this.handleError(err);
    }
  }

  async triggerDriftSim(): Promise<void> {
    try {
      const res = await this.api.simulateDrift({ count: 10, latency_multiplier: 2.8 });
      this.notify(`Injected ${res.injected_count} degraded samples to trigger drift detection.`);
      setTimeout(() => this.refreshAll(), 1500);
    } catch (err) {
      this.handleError(err);
    }
  }

  async acknowledgeAlert(id: string): Promise<void> {
    try {
      await this.api.ackDriftAlert(id);
      this.notify(`Acknowledged alert ${id}.`);
      await this.refreshAll();
    } catch (err) {
      this.handleError(err);
    }
  }

  async reprobeLLM(): Promise<void> {
    try {
      const res = await this.api.probeLLM();
      this.llmStatus = { ...this.llmStatus, profile: res.profile };
      this.notify(`LLM probed: ${res.profile.status} (${res.profile.active_model}).`);
      await this.refreshAll();
    } catch (err) {
      this.handleError(err);
    }
  }

  async saveLLMConfig(): Promise<void> {
    try {
      const res = await this.api.updateLLMConfig({
        base_url: this.llmForm.base_url,
        model: this.llmForm.model,
        token_mode: this.llmForm.token_mode,
        max_tokens: Number(this.llmForm.max_tokens) || 0,
      });
      this.llmStatus = { ...this.llmStatus, profile: res.profile };
      this.notify(`Updated LLM settings (${res.profile.token_mode} mode). Check adaptation log below.`);
      await this.refreshAll();
    } catch (err) {
      this.handleError(err);
    }
  }

  // Inline SVG sparkline helper for zero-dependency time-series trend rendering
  chartPolyline(field: 'overall_score' | 'faithfulness' | 'answer_relevance'): string {
    if (this.timeseries.length < 2) return '';
    const w = 640;
    const h = 150;
    const pad = 12;
    return this.timeseries
      .map((pt, i) => {
        const x = pad + (i / (this.timeseries.length - 1)) * (w - pad * 2);
        const val = Math.max(0, Math.min(1, Number(pt[field] || 0)));
        const y = h - pad - val * (h - pad * 2);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  }

  driftMetricKeys(): string[] {
    return this.driftStatus?.metrics ? Object.keys(this.driftStatus.metrics) : [];
  }

  pct(v: number | null | undefined): string {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
    return `${(Number(v) * 100).toFixed(1)}%`;
  }

  abBarWidth(count: number, total: number): string {
    if (!total) return '0%';
    return `${Math.round((count / total) * 100)}%`;
  }
}
