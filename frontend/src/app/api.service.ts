import { Injectable } from '@angular/core';

export interface AuthUser {
  id: string;
  email: string;
  full_name: string;
  role: string;
}

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly baseUrl = '/api';
  private tokenKey = 'evalgrid_jwt';
  private userKey = 'evalgrid_user';

  getToken(): string | null {
    return localStorage.getItem(this.tokenKey);
  }

  getStoredUser(): AuthUser | null {
    const raw = localStorage.getItem(this.userKey);
    if (!raw) return null;
    try {
      return JSON.parse(raw) as AuthUser;
    } catch {
      return null;
    }
  }

  setSession(token: string, user: AuthUser): void {
    localStorage.setItem(this.tokenKey, token);
    localStorage.setItem(this.userKey, JSON.stringify(user));
  }

  clearSession(): void {
    localStorage.removeItem(this.tokenKey);
    localStorage.removeItem(this.userKey);
  }

  async request<T>(path: string, options: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      ...(options.headers as Record<string, string> | undefined),
    };
    const token = this.getToken();
    if (token) {
      headers['Authorization'] = `Bearer ${token}`;
    }
    const resp = await fetch(`${this.baseUrl}${path}`, {
      ...options,
      headers,
    });
    const text = await resp.text();
    const data = text ? JSON.parse(text) : {};
    if (!resp.ok) {
      const msg = (data && data.detail) ? String(data.detail) : `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return data as T;
  }

  login(email: string, password: string): Promise<{ access_token: string; user: AuthUser }> {
    return this.request('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    });
  }

  register(email: string, full_name: string, password: string): Promise<{ access_token: string; user: AuthUser }> {
    return this.request('/auth/register', {
      method: 'POST',
      body: JSON.stringify({ email, full_name, password }),
    });
  }

  getSummary(): Promise<any> {
    return this.request('/dashboard/summary');
  }

  getTimeseries(): Promise<{ count: number; points: any[] }> {
    return this.request('/timeseries?max_points=30');
  }

  getEvaluations(limit = 30): Promise<{ count: number; items: any[] }> {
    return this.request(`/evaluations?limit=${limit}`);
  }

  evaluate(payload: any): Promise<any> {
    return this.request('/evaluate', { method: 'POST', body: JSON.stringify(payload) });
  }

  liveGenerateEvaluate(payload: any): Promise<any> {
    return this.request('/evaluate/live-generate', { method: 'POST', body: JSON.stringify(payload) });
  }

  runAB(payload: any): Promise<any> {
    return this.request('/ab/run', { method: 'POST', body: JSON.stringify(payload) });
  }

  listABRuns(): Promise<{ count: number; items: any[] }> {
    return this.request('/ab/runs');
  }

  listDatasets(): Promise<{ count: number; items: any[] }> {
    return this.request('/datasets');
  }

  listCases(datasetId: string): Promise<{ count: number; items: any[] }> {
    return this.request(`/datasets/${datasetId}/cases`);
  }

  createCase(datasetId: string, payload: any): Promise<any> {
    return this.request(`/datasets/${datasetId}/cases`, { method: 'POST', body: JSON.stringify(payload) });
  }

  seedDatasets(forceDownload = false): Promise<any> {
    return this.request(`/datasets/seed?force_download=${forceDownload}`, { method: 'POST' });
  }

  generateSynthetic(payload: any): Promise<any> {
    return this.request('/datasets/synthetic/generate', { method: 'POST', body: JSON.stringify(payload) });
  }

  ingestTraffic(payload: any): Promise<any> {
    return this.request('/telemetry/ingest', { method: 'POST', body: JSON.stringify(payload) });
  }

  simulateDrift(payload: any): Promise<any> {
    return this.request('/telemetry/simulate-drift', { method: 'POST', body: JSON.stringify(payload) });
  }

  getQueueStatus(): Promise<any> {
    return this.request('/telemetry/queue');
  }

  getDriftStatus(): Promise<any> {
    return this.request('/drift/status');
  }

  listDriftAlerts(): Promise<{ count: number; items: any[] }> {
    return this.request('/drift/alerts');
  }

  ackDriftAlert(alertId: string): Promise<any> {
    return this.request(`/drift/alerts/${alertId}/acknowledge`, { method: 'POST' });
  }

  getLLMStatus(): Promise<any> {
    return this.request('/llm/status');
  }

  getLLMModels(): Promise<{ count: number; models: any[] }> {
    return this.request('/llm/models');
  }

  probeLLM(): Promise<any> {
    return this.request('/llm/probe', { method: 'POST' });
  }

  updateLLMConfig(payload: any): Promise<any> {
    return this.request('/llm/config', { method: 'POST', body: JSON.stringify(payload) });
  }

  getLogs(eventFilter = '', levelFilter = ''): Promise<{ count: number; items: any[] }> {
    const qs = new URLSearchParams({ limit: '80' });
    if (eventFilter) qs.set('event', eventFilter);
    if (levelFilter) qs.set('level', levelFilter);
    return this.request(`/logs?${qs.toString()}`);
  }

  getIntegrations(): Promise<any> {
    return this.request('/integrations/status');
  }
}
