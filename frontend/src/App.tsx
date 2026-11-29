import { useEffect, useState } from "react";

import {
  Activity,
  BrainCircuit,
  ChartNoAxesCombined,
  Shield,
  ShieldAlert,
  FlaskConical,
  LayoutDashboard,
  Settings,
  ChevronDown,
  Cpu,
  Zap,
  Target,
  CheckCircle2,
} from "lucide-react";

import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";

type ApiModel = {
  model: string;
  clean_accuracy: number;
  avg_robust_accuracy: number;
  avg_attack_success_rate: number;
};

type ApiAttackResult = {
  model: string;
  attack: "FGSM" | "PGD" | string;
  epsilon: number;
  clean_accuracy: number;
  robust_accuracy: number;
  attack_success_rate: number;
};

type MetricsResponse = {
  status: string;
  dataset: string;
  test_samples: number;
  test_results: {
    best_validation_accuracy: number;
    test_loss: number;
    test_accuracy: number;
  };
  models: ApiModel[];
  attack_comparison: ApiAttackResult[];
};

type ChartPoint = {
  epsilon: string;
  baseline: number;
  fgsm: number;
  pgd: number;
};

const API_BASE_URL = "http://127.0.0.1:8000";

const modelPresentation: Record<
  string,
  { name: string; file: string; type: string; color: string; dot: string }
> = {
  Baseline: {
    name: "Baseline CNN",
    file: "cnn_baseline_validated.pth",
    type: "Standard Training",
    color: "text-slate-300",
    dot: "bg-slate-400",
  },
  "FGSM Defense": {
    name: "FGSM Defense",
    file: "cnn_fgsm_adversarial.pth",
    type: "Adversarial Training",
    color: "text-cyan-400",
    dot: "bg-cyan-400",
  },
  "PGD Defense": {
    name: "PGD Defense",
    file: "cnn_pgd_adversarial.pth",
    type: "Adversarial Training",
    color: "text-violet-400",
    dot: "bg-violet-400",
  },
};

function Sidebar({
  apiStatus,
}: {
  apiStatus: "checking" | "connected" | "disconnected";
}) {
  const navigation = [
    { label: "Overview", icon: LayoutDashboard, active: true },
    { label: "Models", icon: BrainCircuit },
    { label: "Attacks Lab", icon: ShieldAlert },
    { label: "Defense & Training", icon: Shield },
    { label: "Evaluation", icon: ChartNoAxesCombined },
    { label: "Experiments", icon: FlaskConical },
  ];

  return (
    <aside className="flex w-64 shrink-0 flex-col border-r border-white/[0.07] bg-[#0b1019]">
      <div className="flex h-20 items-center gap-3 border-b border-white/[0.07] px-6">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-400/10 text-cyan-400">
          <Shield size={23} />
        </div>
        <div>
          <h1 className="text-base font-bold tracking-wide text-white">
            ADVERSARIAL
          </h1>
          <p className="text-[10px] tracking-[0.24em] text-slate-500">
            ROBUSTNESS LAB
          </p>
        </div>
      </div>

      <div className="px-4 pt-8">
        <p className="mb-3 px-3 text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-600">
          Workspace
        </p>

        <nav className="space-y-1">
          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <button
                key={item.label}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-3 text-left text-sm transition ${
                  item.active
                    ? "border border-cyan-400/15 bg-cyan-400/10 text-cyan-300"
                    : "text-slate-400 hover:bg-white/[0.04] hover:text-white"
                }`}
              >
                <Icon size={18} />
                {item.label}
                {item.active && (
                  <span className="ml-auto h-1.5 w-1.5 rounded-full bg-cyan-400" />
                )}
              </button>
            );
          })}
        </nav>
      </div>

      <div className="mt-auto p-4">
        <div className="rounded-xl border border-white/[0.07] bg-[#111a27] p-4">
          <div className="mb-3 flex items-center gap-2 text-cyan-400">
            <Activity size={16} />
            <span className="text-xs font-semibold">SYSTEM STATUS</span>
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <span
              className={`h-2 w-2 rounded-full ${
                apiStatus === "connected"
                  ? "bg-emerald-400"
                  : apiStatus === "checking"
                    ? "bg-amber-400"
                    : "bg-red-400"
              }`}
            />
            {apiStatus === "connected"
              ? "API connected"
              : apiStatus === "checking"
                ? "Checking API..."
                : "API disconnected"}
          </div>
          <p className="mt-2 text-[10px] text-slate-600">
            {apiStatus === "connected"
              ? "FastAPI backend is responding"
              : apiStatus === "checking"
                ? "Checking backend connection"
                : "Backend is unavailable"}
          </p>
        </div>
        <button className="mt-4 flex w-full items-center gap-3 px-3 py-2 text-sm text-slate-500 hover:text-white">
          <Settings size={17} />
          Settings
        </button>
      </div>
    </aside>
  );
}

function MetricCard({
  title,
  value,
  description,
  icon: Icon,
  color,
}: {
  title: string;
  value: string;
  description: string;
  icon: typeof Activity;
  color: string;
}) {
  return (
    <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-5 transition hover:border-white/15">
      <div className="flex items-center justify-between">
        <p className="text-sm text-slate-400">{title}</p>
        <div className={`rounded-lg bg-white/[0.04] p-2 ${color}`}>
          <Icon size={19} />
        </div>
      </div>
      <p className="mt-5 text-3xl font-semibold tracking-tight text-white">
        {value}
      </p>
      <p className="mt-2 text-xs text-slate-500">{description}</p>
    </div>
  );
}

function RobustnessChart({
  title,
  data,
}: {
  title: string;
  data: ChartPoint[];
}) {
  return (
    <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-5">
      <div className="mb-6">
        <h3 className="font-semibold text-white">{title}</h3>
        <p className="mt-1 text-xs text-slate-500">
          Robust accuracy · CIFAR-10 test set
        </p>
      </div>

      <div className="h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <CartesianGrid
              stroke="#263244"
              strokeDasharray="3 3"
              vertical={false}
            />
            <XAxis
              dataKey="epsilon"
              stroke="#64748b"
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <YAxis
              domain={[0, 100]}
              stroke="#64748b"
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              tickFormatter={(value) => `${value}%`}
            />
            <Tooltip
              contentStyle={{
                background: "#111a27",
                border: "1px solid #334155",
                borderRadius: 8,
                color: "#fff",
              }}
              formatter={(value) => [`${value}%`, "Robust accuracy"]}
              labelFormatter={(label) => `Epsilon: ${label}`}
            />
            <Legend wrapperStyle={{ fontSize: 11, color: "#94a3b8" }} />
            <Line
              name="Baseline"
              type="monotone"
              dataKey="baseline"
              stroke="#94a3b8"
              strokeWidth={2}
              dot={{ r: 3 }}
            />
            <Line
              name="FGSM Defense"
              type="monotone"
              dataKey="fgsm"
              stroke="#22d3ee"
              strokeWidth={2.5}
              dot={{ r: 3 }}
            />
            <Line
              name="PGD Defense"
              type="monotone"
              dataKey="pgd"
              stroke="#a78bfa"
              strokeWidth={2.5}
              dot={{ r: 3 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-3 text-[10px] text-slate-600">
        X-axis: epsilon · Y-axis: robust accuracy (%)
      </p>
    </div>
  );
}

function App() {
  const [apiStatus, setApiStatus] = useState<
    "checking" | "connected" | "disconnected"
  >("checking");
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [metricsError, setMetricsError] = useState<string | null>(null);

  useEffect(() => {
    let isMounted = true;

    const loadDashboardData = async () => {
      try {
        const healthResponse = await fetch(`${API_BASE_URL}/api/health`);
        if (!healthResponse.ok) {
          throw new Error("Backend health check failed");
        }

        const healthData = await healthResponse.json();
        if (isMounted) {
          setApiStatus(
            healthData.status === "healthy" ? "connected" : "disconnected",
          );
        }

        const metricsResponse = await fetch(`${API_BASE_URL}/api/metrics`);
        if (!metricsResponse.ok) {
          throw new Error(`Metrics request failed (${metricsResponse.status})`);
        }

        const metricsData: MetricsResponse = await metricsResponse.json();

        if (metricsData.status !== "success") {
          throw new Error("API returned an unsuccessful metrics response");
        }

        if (isMounted) {
          setMetrics(metricsData);
          setMetricsError(null);
        }
      } catch (error) {
        if (isMounted) {
          setApiStatus("disconnected");
          setMetricsError(
            error instanceof Error
              ? error.message
              : "Could not load experimental metrics",
          );
        }
      }
    };

    loadDashboardData();

    return () => {
      isMounted = false;
    };
  }, []);

  const modelCards =
    metrics?.models.map((model) => {
      const presentation = modelPresentation[model.model] ?? {
        name: model.model,
        file: "Model file not specified",
        type: "Training information unavailable",
        color: "text-slate-300",
        dot: "bg-slate-400",
      };

      const fgsmAtPointZeroOne = metrics.attack_comparison.find(
        (result) =>
          result.model === model.model &&
          result.attack === "FGSM" &&
          Math.abs(result.epsilon - 0.01) < 0.000001,
      );

      return {
        ...presentation,
        key: model.model,
        accuracy: `${model.clean_accuracy.toFixed(2)}%`,
        robust: fgsmAtPointZeroOne
          ? `${fgsmAtPointZeroOne.robust_accuracy.toFixed(2)}%`
          : "N/A",
      };
    }) ?? [];

  const createAttackChartData = (attack: string): ChartPoint[] => {
    if (!metrics) return [];

    const rows = metrics.attack_comparison.filter(
      (result) => result.attack === attack,
    );
    const epsilons = [...new Set(rows.map((result) => result.epsilon))].sort(
      (a, b) => a - b,
    );

    return epsilons.map((epsilon) => {
      const valueFor = (modelName: string) =>
        rows.find(
          (result) =>
            result.model === modelName &&
            Math.abs(result.epsilon - epsilon) < 0.000001,
        )?.robust_accuracy ?? 0;

      return {
        epsilon: epsilon.toFixed(2),
        baseline: valueFor("Baseline"),
        fgsm: valueFor("FGSM Defense"),
        pgd: valueFor("PGD Defense"),
      };
    });
  };

  const fgsmChartData = createAttackChartData("FGSM");
  const pgdChartData = createAttackChartData("PGD");
  const attackCount = metrics
    ? new Set(metrics.attack_comparison.map((result) => result.attack)).size
    : 0;

  return (
    <div className="flex min-h-screen bg-[#080d15] text-slate-200">
      <Sidebar apiStatus={apiStatus} />

      <main className="min-w-0 flex-1">
        <header className="flex h-20 items-center justify-between border-b border-white/[0.07] px-8">
          <div>
            <p className="text-xs text-slate-500">Workspace / Overview</p>
            <h2 className="mt-1 text-lg font-semibold text-white">Dashboard</h2>
          </div>

          <div className="flex items-center gap-4">
            <div className="hidden items-center gap-2 rounded-full border border-white/[0.08] bg-[#101722] px-3 py-2 sm:flex">
              <span className="h-2 w-2 rounded-full bg-cyan-400" />
              <span className="text-xs text-slate-400">
                {metrics?.dataset ?? "CIFAR-10"}
              </span>
              <ChevronDown size={14} className="text-slate-500" />
            </div>
            <div className="flex h-9 w-9 items-center justify-center rounded-full border border-white/10 bg-[#172233] text-xs font-bold text-cyan-300">
              AI
            </div>
          </div>
        </header>

        <div className="mx-auto max-w-[1500px] space-y-8 p-8">
          <section className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="mb-2 flex items-center gap-2 text-xs font-medium uppercase tracking-[0.2em] text-cyan-400">
                <Activity size={14} />
                Machine Learning Security
              </div>
              <h1 className="text-3xl font-bold tracking-tight text-white">
                Adversarial Robustness
              </h1>
              <p className="mt-2 text-sm text-slate-400">
                Monitor model performance, adversarial attacks and defense mechanisms.
              </p>
            </div>

            <div className="flex items-center gap-2 rounded-lg border border-white/[0.08] bg-[#101722] px-4 py-2 text-xs text-slate-400">
              {metrics ? (
                <>
                  <CheckCircle2 size={15} className="text-emerald-400" />
                  Experimental results loaded from API
                </>
              ) : (
                <>
                  <Activity size={15} className="text-amber-400" />
                  {metricsError ? "Could not load experimental results" : "Loading experimental results..."}
                </>
              )}
            </div>
          </section>

          {metricsError && (
            <div className="rounded-xl border border-rose-400/20 bg-rose-400/5 p-4 text-sm text-rose-300">
              {metricsError}. Check that the FastAPI backend is running and
              that the metrics files are available.
            </div>
          )}

          {!metrics && !metricsError && (
            <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-6 text-sm text-slate-400">
              Loading metrics from the research results...
            </div>
          )}

          {metrics && (
            <>
              <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                <MetricCard
                  title="Test Accuracy"
                  value={`${metrics.test_results.test_accuracy.toFixed(2)}%`}
                  description="Baseline CNN · CIFAR-10"
                  icon={Target}
                  color="text-cyan-400"
                />
                <MetricCard
                  title="Evaluated Models"
                  value={String(metrics.models.length)}
                  description={metrics.models.map((model) => model.model).join(", ")}
                  icon={BrainCircuit}
                  color="text-violet-400"
                />
                <MetricCard
                  title="Attack Methods"
                  value={String(attackCount)}
                  description={[...new Set(metrics.attack_comparison.map((row) => row.attack))].join(" and ")}
                  icon={ShieldAlert}
                  color="text-rose-400"
                />
                <MetricCard
                  title="Test Samples"
                  value={metrics.test_samples.toLocaleString("en-US")}
                  description={`${metrics.dataset} test dataset`}
                  icon={Cpu}
                  color="text-amber-400"
                />
              </section>

              <section>
                <div className="mb-4 flex items-center justify-between">
                  <div>
                    <h2 className="text-lg font-semibold text-white">
                      Model performance
                    </h2>
                    <p className="mt-1 text-xs text-slate-500">
                      Summary of trained neural network models
                    </p>
                  </div>
                  <span className="text-xs text-slate-500">
                    {metrics.models.length} models
                  </span>
                </div>

                <div className="grid gap-4 xl:grid-cols-3">
                  {modelCards.map((model) => (
                    <div
                      key={model.key}
                      className="rounded-xl border border-white/[0.07] bg-[#101722] p-5"
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <span className={`h-2 w-2 rounded-full ${model.dot}`} />
                          <h3 className={`font-semibold ${model.color}`}>
                            {model.name}
                          </h3>
                        </div>
                        <BrainCircuit size={18} className="text-slate-600" />
                      </div>

                      <p className="mt-2 truncate text-[10px] text-slate-600">
                        {model.file}
                      </p>

                      <div className="mt-6 grid grid-cols-2 gap-4">
                        <div>
                          <p className="text-xs text-slate-500">Clean accuracy</p>
                          <p className="mt-1 text-2xl font-semibold text-white">
                            {model.accuracy}
                          </p>
                        </div>
                        <div>
                          <p className="text-xs text-slate-500">
                            FGSM robust · ε=0.01
                          </p>
                          <p className={`mt-1 text-2xl font-semibold ${model.color}`}>
                            {model.robust}
                          </p>
                        </div>
                      </div>

                      <div className="mt-5 flex items-center gap-2 border-t border-white/[0.06] pt-4 text-xs text-slate-500">
                        <Zap size={14} />
                        {model.type}
                      </div>
                    </div>
                  ))}
                </div>
              </section>

              <section>
                <div className="mb-4">
                  <h2 className="text-lg font-semibold text-white">
                    Robustness analysis
                  </h2>
                  <p className="mt-1 text-xs text-slate-500">
                    Comparison of all three models under adversarial attacks
                  </p>
                </div>

                <div className="grid gap-4 xl:grid-cols-2">
                  <RobustnessChart title="FGSM attack" data={fgsmChartData} />
                  <RobustnessChart title="PGD attack" data={pgdChartData} />
                </div>
              </section>

              <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.07] py-5 text-[11px] text-slate-600">
                <span>Adversarial Lab · {metrics.dataset} Research Project</span>
                <span>
                  Metrics: final test evaluation · {metrics.test_samples.toLocaleString("en-US")} samples
                </span>
              </footer>
            </>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
