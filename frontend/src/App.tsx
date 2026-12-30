import { useEffect, useMemo, useState } from "react";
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
  Database,
  FileCode2,
  Info,
  RefreshCw,
  Trash2,
  CalendarClock,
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
  BarChart,
  Bar,
} from "recharts";

type ApiModel = {
  model: string;
  clean_accuracy: number;
  avg_robust_accuracy: number;
  avg_attack_success_rate: number;
};

type AttackRunResponse = {
  status: string;
  model: string;
  attack: "FGSM" | "PGD";
  dataset: string;
  device: string;
  epsilon: number;
  alpha: number | null;
  steps: number | null;
  random_start: boolean | null;
  seed: number;
  samples_evaluated: number;
  clean_accuracy: number;
  robust_accuracy: number;
  attack_success_rate: number;
  clean_correct: number;
  successful_attacks: number;
  elapsed_seconds: number;
  example: {
    true_label: string;
    clean_prediction: string;
    adversarial_prediction: string;
    clean_image: string;
    adversarial_image: string;
    attack_successful: boolean;
  };
  metric_definition: string;
  experiment_id?: number;
  saved_to_history?: boolean;
};

function describeExample(example: AttackRunResponse["example"]) {
  if (example.attack_successful) {
    return "Atak zmienił poprawną klasyfikację. To pierwsza próbka, na której atak się powiódł.";
  }
  if (example.clean_prediction === example.true_label) {
    return "Atak nie zmienił poprawnej klasyfikacji tej próbki. Żaden atak w tym uruchomieniu się nie powiódł.";
  }
  return "Model mylił się już przed atakiem, tak jak na wszystkich próbkach w tym uruchomieniu.";
}

type ApiAttackResult = {
  model: string;
  attack: string;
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

type BaselineTrainingHistory = {
  train_loss: number[];
  train_accuracy: number[];
  val_loss: number[];
  val_accuracy: number[];
};

type AdversarialTrainingEpoch = {
  epoch: number;
  train_loss: number;
  train_accuracy?: number;
  train_adversarial_accuracy?: number;
  val_loss: number;
  val_clean_accuracy: number;
  val_robust_accuracy: number;
};

type TrainingHistoryResponse = {
  status: string;
  dataset: string;
  epochs: number;
  histories: {
    baseline: BaselineTrainingHistory;
    fgsm: AdversarialTrainingEpoch[];
    pgd: AdversarialTrainingEpoch[];
  };
};


type ExperimentRecord = {
  id: number;
  created_at: string;
  model: string;
  attack: "FGSM" | "PGD";
  dataset: string;
  device: string;
  epsilon: number;
  alpha: number | null;
  steps: number | null;
  random_start: boolean | null;
  samples_evaluated: number;
  clean_accuracy: number;
  robust_accuracy: number;
  attack_success_rate: number;
  successful_attacks: number;
  elapsed_seconds: number;
};

type ExperimentsResponse = {
  status: string;
  total: number;
  experiments: ExperimentRecord[];
};

type Page =
  | "Overview"
  | "Models"
  | "Attacks Lab"
  | "Defense & Training"
  | "Evaluation"
  | "Experiments"
  | "Settings";

type ChartPoint = {
  epsilon: string;
  baseline: number;
  fgsm: number;
  pgd: number;
};

type TrainingChartPoint = {
  epoch: number;
  train: number;
  validation: number;
  clean?: number;
};

const API_BASE_URL = "http://127.0.0.1:8000";

const modelPresentation: Record<
  string,
  {
    name: string;
    file: string;
    training: string;
    method: string;
    color: string;
    dot: string;
    description: string;
  }
> = {
  Baseline: {
    name: "Baseline CNN",
    file: "cnn_baseline_validated.pth",
    training: "Standard Training",
    method: "Standard empirical risk minimization",
    color: "text-slate-300",
    dot: "bg-slate-400",
    description:
      "Model bazowy trenowany na czystych przykładach CIFAR-10. Stanowi punkt odniesienia dla oceny skuteczności ataków i metod obrony.",
  },
  "FGSM Defense": {
    name: "FGSM Defense",
    file: "cnn_fgsm_adversarial.pth",
    training: "Adversarial Training",
    method: "FGSM adversarial training",
    color: "text-cyan-400",
    dot: "bg-cyan-400",
    description:
      "Model trenowany z wykorzystaniem przykładów adversarialnych generowanych metodą FGSM.",
  },
  "PGD Defense": {
    name: "PGD Defense",
    file: "cnn_pgd_adversarial.pth",
    training: "Adversarial Training",
    method: "PGD adversarial training",
    color: "text-violet-400",
    dot: "bg-violet-400",
    description:
      "Model trenowany z wykorzystaniem iteracyjnych przykładów adversarialnych generowanych metodą PGD.",
  },
};

const navigation: { label: Page; icon: typeof Activity }[] = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Models", icon: BrainCircuit },
  { label: "Attacks Lab", icon: ShieldAlert },
  { label: "Defense & Training", icon: Shield },
  { label: "Evaluation", icon: ChartNoAxesCombined },
  { label: "Experiments", icon: FlaskConical },
];

function Sidebar({
  apiStatus,
  page,
  onNavigate,
}: {
  apiStatus: "checking" | "connected" | "disconnected";
  page: Page;
  onNavigate: (page: Page) => void;
}) {
  return (
    <aside className="flex min-h-screen w-64 shrink-0 flex-col border-r border-white/[0.07] bg-[#0b1019]">
      <div className="flex h-20 items-center gap-3 border-b border-white/[0.07] px-6">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-400/10 text-cyan-400">
          <Shield size={23} />
        </div>
        <div>
          <h1 className="text-base font-bold tracking-wide text-white">ADVERSARIAL</h1>
          <p className="text-[10px] tracking-[0.24em] text-slate-500">ROBUSTNESS LAB</p>
        </div>
      </div>

      <div className="px-4 pt-8">
        <p className="mb-3 px-3 text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-600">
          Workspace
        </p>
        <nav className="space-y-1">
          {navigation.map((item) => {
            const Icon = item.icon;
            const active = page === item.label;
            return (
              <button
                key={item.label}
                onClick={() => onNavigate(item.label)}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-3 text-left text-sm transition ${
                  active
                    ? "border border-cyan-400/15 bg-cyan-400/10 text-cyan-300"
                    : "text-slate-400 hover:bg-white/[0.04] hover:text-white"
                }`}
              >
                <Icon size={18} />
                {item.label}
                {active && <span className="ml-auto h-1.5 w-1.5 rounded-full bg-cyan-400" />}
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
        <button
          onClick={() => onNavigate("Settings")}
          className={`mt-4 flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm ${
            page === "Settings" ? "text-cyan-300" : "text-slate-500 hover:text-white"
          }`}
        >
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
      <p className="mt-5 text-3xl font-semibold tracking-tight text-white">{value}</p>
      <p className="mt-2 text-xs text-slate-500">{description}</p>
    </div>
  );
}

function RobustnessChart({ title, data }: { title: string; data: ChartPoint[] }) {
  return (
    <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-5">
      <div className="mb-6">
        <h3 className="font-semibold text-white">{title}</h3>
        <p className="mt-1 text-xs text-slate-500">Robust accuracy · CIFAR-10 test set</p>
      </div>
      <div className="h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <CartesianGrid stroke="#263244" strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="epsilon" stroke="#64748b" tick={{ fill: "#94a3b8", fontSize: 11 }} axisLine={false} tickLine={false} />
            <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fill: "#94a3b8", fontSize: 11 }} axisLine={false} tickLine={false} tickFormatter={(value) => `${value}%`} />
            <Tooltip
              contentStyle={{ background: "#111a27", border: "1px solid #334155", borderRadius: 8, color: "#fff" }}
              formatter={(value) => [`${value}%`, "Robust accuracy"]}
              labelFormatter={(label) => `Epsilon: ${label}`}
            />
            <Legend wrapperStyle={{ fontSize: 11, color: "#94a3b8" }} />
            <Line name="Baseline" type="monotone" dataKey="baseline" stroke="#94a3b8" strokeWidth={2} dot={{ r: 3 }} />
            <Line name="FGSM Defense" type="monotone" dataKey="fgsm" stroke="#22d3ee" strokeWidth={2.5} dot={{ r: 3 }} />
            <Line name="PGD Defense" type="monotone" dataKey="pgd" stroke="#a78bfa" strokeWidth={2.5} dot={{ r: 3 }} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-3 text-[10px] text-slate-600">X-axis: epsilon · Y-axis: robust accuracy (%)</p>
    </div>
  );
}

function PageHeader({ eyebrow, title, description }: { eyebrow: string; title: string; description: string }) {
  return (
    <section className="mb-7">
      <div className="mb-2 flex items-center gap-2 text-xs font-medium uppercase tracking-[0.2em] text-cyan-400">
        <Activity size={14} />
        {eyebrow}
      </div>
      <h1 className="text-3xl font-bold tracking-tight text-white">{title}</h1>
      <p className="mt-2 text-sm text-slate-400">{description}</p>
    </section>
  );
}

function OverviewPage({ metrics }: { metrics: MetricsResponse }) {
  const modelCards = metrics.models.map((model) => {
    const presentation = modelPresentation[model.model] ?? {
      name: model.model,
      file: "Model file not specified",
      training: "Training information unavailable",
      method: "Not specified",
      color: "text-slate-300",
      dot: "bg-slate-400",
      description: "Brak opisu modelu.",
    };
    const robust = metrics.attack_comparison.find(
      (row) => row.model === model.model && row.attack === "FGSM" && Math.abs(row.epsilon - 0.01) < 0.000001,
    );
    return { ...presentation, key: model.model, accuracy: model.clean_accuracy, robust: robust?.robust_accuracy };
  });

  const chartData = (attack: string): ChartPoint[] => {
    const rows = metrics.attack_comparison.filter((row) => row.attack === attack);
    const epsilons = [...new Set(rows.map((row) => row.epsilon))].sort((a, b) => a - b);
    return epsilons.map((epsilon) => {
      const valueFor = (modelName: string) =>
        rows.find((row) => row.model === modelName && Math.abs(row.epsilon - epsilon) < 0.000001)?.robust_accuracy ?? 0;
      return { epsilon: epsilon.toFixed(2), baseline: valueFor("Baseline"), fgsm: valueFor("FGSM Defense"), pgd: valueFor("PGD Defense") };
    });
  };

  const attacks = [...new Set(metrics.attack_comparison.map((row) => row.attack))];

  return (
    <>
      <PageHeader eyebrow="Machine Learning Security" title="Adversarial Robustness" description="Monitor model performance, adversarial attacks and defense mechanisms." />
      <div className="mb-8 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard title="Test Accuracy" value={`${metrics.test_results.test_accuracy.toFixed(2)}%`} description="Baseline CNN · CIFAR-10" icon={Target} color="text-cyan-400" />
        <MetricCard title="Evaluated Models" value={String(metrics.models.length)} description={metrics.models.map((model) => model.model).join(", ")} icon={BrainCircuit} color="text-violet-400" />
        <MetricCard title="Attack Methods" value={String(attacks.length)} description={attacks.join(" and ")} icon={ShieldAlert} color="text-rose-400" />
        <MetricCard title="Test Samples" value={metrics.test_samples.toLocaleString("en-US")} description={`${metrics.dataset} test dataset`} icon={Cpu} color="text-amber-400" />
      </div>

      <section className="mb-8">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold text-white">Model performance</h2>
            <p className="mt-1 text-xs text-slate-500">Summary of trained neural network models</p>
          </div>
          <span className="text-xs text-slate-500">{metrics.models.length} models</span>
        </div>
        <div className="grid gap-4 xl:grid-cols-3">
          {modelCards.map((model) => (
            <div key={model.key} className="rounded-xl border border-white/[0.07] bg-[#101722] p-5">
              <div className="flex items-center gap-2">
                <span className={`h-2 w-2 rounded-full ${model.dot}`} />
                <h3 className={`font-semibold ${model.color}`}>{model.name}</h3>
              </div>
              <p className="mt-2 truncate text-[10px] text-slate-600">{model.file}</p>
              <div className="mt-6 grid grid-cols-2 gap-4">
                <div><p className="text-xs text-slate-500">Clean accuracy</p><p className="mt-1 text-2xl font-semibold text-white">{model.accuracy.toFixed(2)}%</p></div>
                <div><p className="text-xs text-slate-500">FGSM robust · ε=0.01</p><p className={`mt-1 text-2xl font-semibold ${model.color}`}>{model.robust === undefined ? "N/A" : `${model.robust.toFixed(2)}%`}</p></div>
              </div>
              <div className="mt-5 flex items-center gap-2 border-t border-white/[0.06] pt-4 text-xs text-slate-500"><Zap size={14} />{model.training}</div>
            </div>
          ))}
        </div>
      </section>

      <section>
        <div className="mb-4"><h2 className="text-lg font-semibold text-white">Robustness analysis</h2><p className="mt-1 text-xs text-slate-500">Comparison of all models under adversarial attacks</p></div>
        <div className="grid gap-4 xl:grid-cols-2">
          <RobustnessChart title="FGSM attack" data={chartData("FGSM")} />
          <RobustnessChart title="PGD attack" data={chartData("PGD")} />
        </div>
      </section>
    </>
  );
}

function ModelsPage({ metrics }: { metrics: MetricsResponse }) {
  const [selectedModel, setSelectedModel] = useState(metrics.models[0]?.model ?? "Baseline");
  const selected = metrics.models.find((model) => model.model === selectedModel) ?? metrics.models[0];
  const presentation = modelPresentation[selected.model] ?? {
    name: selected.model,
    file: "Model file not specified",
    training: "Training information unavailable",
    method: "Not specified",
    color: "text-slate-300",
    dot: "bg-slate-400",
    description: "Brak opisu modelu.",
  };

  const attackRows = metrics.attack_comparison
    .filter((row) => row.model === selected.model)
    .sort((a, b) => a.attack.localeCompare(b.attack) || a.epsilon - b.epsilon);

  return (
    <>
      <PageHeader eyebrow="Model Registry" title="Models" description="Przegląd modeli CNN wytrenowanych i ocenionych w projekcie Adversarial Robustness." />

      <div className="mb-6 grid gap-4 md:grid-cols-3">
        {metrics.models.map((model) => {
          const info = modelPresentation[model.model] ?? modelPresentation.Baseline;
          const active = selectedModel === model.model;
          return (
            <button
              key={model.model}
              onClick={() => setSelectedModel(model.model)}
              className={`rounded-xl border p-5 text-left transition ${
                active ? "border-cyan-400/40 bg-cyan-400/[0.07]" : "border-white/[0.07] bg-[#101722] hover:border-white/20"
              }`}
            >
              <div className="mb-4 flex items-center justify-between">
                <span className={`flex items-center gap-2 text-sm font-semibold ${info.color}`}><span className={`h-2 w-2 rounded-full ${info.dot}`} />{info.name}</span>
                {active && <CheckCircle2 size={17} className="text-cyan-400" />}
              </div>
              <p className="text-xs text-slate-500">Clean accuracy</p>
              <p className="mt-1 text-3xl font-semibold text-white">{model.clean_accuracy.toFixed(2)}%</p>
              <p className="mt-3 text-xs text-slate-500">Średnia robust accuracy</p>
              <p className={`mt-1 text-xl font-semibold ${info.color}`}>{model.avg_robust_accuracy.toFixed(2)}%</p>
            </button>
          );
        })}
      </div>

      <div className="grid gap-5 xl:grid-cols-[1.05fr_0.95fr]">
        <section className="rounded-xl border border-white/[0.07] bg-[#101722] p-6">
          <div className="mb-5 flex items-center justify-between">
            <div><p className="text-xs uppercase tracking-[0.16em] text-cyan-400">Selected model</p><h2 className="mt-2 text-xl font-semibold text-white">{presentation.name}</h2></div>
            <div className={`rounded-xl bg-white/[0.04] p-3 ${presentation.color}`}><BrainCircuit size={23} /></div>
          </div>
          <p className="mb-6 text-sm leading-6 text-slate-400">{presentation.description}</p>
          <div className="space-y-4">
            <div className="flex items-start gap-3 border-t border-white/[0.06] pt-4"><FileCode2 className="mt-0.5 text-slate-500" size={18} /><div><p className="text-xs text-slate-500">Weights file</p><p className="mt-1 break-all text-sm text-slate-200">{presentation.file}</p></div></div>
            <div className="flex items-start gap-3 border-t border-white/[0.06] pt-4"><Zap className="mt-0.5 text-slate-500" size={18} /><div><p className="text-xs text-slate-500">Training strategy</p><p className="mt-1 text-sm text-slate-200">{presentation.training}</p></div></div>
            <div className="flex items-start gap-3 border-t border-white/[0.06] pt-4"><Shield className="mt-0.5 text-slate-500" size={18} /><div><p className="text-xs text-slate-500">Method</p><p className="mt-1 text-sm text-slate-200">{presentation.method}</p></div></div>
            <div className="flex items-start gap-3 border-t border-white/[0.06] pt-4"><Database className="mt-0.5 text-slate-500" size={18} /><div><p className="text-xs text-slate-500">Evaluation dataset</p><p className="mt-1 text-sm text-slate-200">{metrics.dataset} · {metrics.test_samples.toLocaleString("en-US")} test samples</p></div></div>
          </div>
        </section>

        <section className="rounded-xl border border-white/[0.07] bg-[#101722] p-6">
          <div className="mb-5"><h2 className="text-lg font-semibold text-white">Model metrics</h2><p className="mt-1 text-xs text-slate-500">Values from final evaluation summary</p></div>
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-lg bg-[#0b121d] p-4"><p className="text-xs text-slate-500">Clean accuracy</p><p className="mt-2 text-2xl font-semibold text-white">{selected.clean_accuracy.toFixed(2)}%</p></div>
            <div className="rounded-lg bg-[#0b121d] p-4"><p className="text-xs text-slate-500">Avg. robust accuracy</p><p className="mt-2 text-2xl font-semibold text-cyan-300">{selected.avg_robust_accuracy.toFixed(2)}%</p></div>
            <div className="rounded-lg bg-[#0b121d] p-4"><p className="text-xs text-slate-500">Avg. attack success rate</p><p className="mt-2 text-2xl font-semibold text-rose-300">{selected.avg_attack_success_rate.toFixed(2)}%</p></div>
            <div className="rounded-lg bg-[#0b121d] p-4"><p className="text-xs text-slate-500">Attack configurations</p><p className="mt-2 text-2xl font-semibold text-white">{attackRows.length}</p></div>
          </div>
          <div className="mt-6 h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={[{ metric: "Clean", value: selected.clean_accuracy }, { metric: "Robust avg.", value: selected.avg_robust_accuracy }, { metric: "Attack success", value: selected.avg_attack_success_rate }]}>
                <CartesianGrid stroke="#263244" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="metric" stroke="#64748b" tick={{ fill: "#94a3b8", fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fill: "#94a3b8", fontSize: 10 }} axisLine={false} tickLine={false} tickFormatter={(v) => `${v}%`} />
                <Tooltip contentStyle={{ background: "#111a27", border: "1px solid #334155", borderRadius: 8, color: "#fff" }} formatter={(v) => [`${Number(v).toFixed(2)}%`, "Value"]} />
                <Bar dataKey="value" fill="#22d3ee" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      <section className="mt-5 overflow-hidden rounded-xl border border-white/[0.07] bg-[#101722]">
        <div className="border-b border-white/[0.07] p-5"><h2 className="font-semibold text-white">Attack evaluation for {presentation.name}</h2><p className="mt-1 text-xs text-slate-500">Per-attack metrics from the final test evaluation</p></div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[650px] text-left text-sm">
            <thead className="bg-white/[0.025] text-xs text-slate-500"><tr><th className="px-5 py-3 font-medium">Attack</th><th className="px-5 py-3 font-medium">Epsilon</th><th className="px-5 py-3 font-medium">Clean accuracy</th><th className="px-5 py-3 font-medium">Robust accuracy</th><th className="px-5 py-3 font-medium">Attack success rate</th></tr></thead>
            <tbody>{attackRows.map((row) => <tr key={`${row.attack}-${row.epsilon}`} className="border-t border-white/[0.05]"><td className="px-5 py-3 text-slate-200">{row.attack}</td><td className="px-5 py-3 font-mono text-slate-400">{row.epsilon.toFixed(2)}</td><td className="px-5 py-3 text-slate-300">{row.clean_accuracy.toFixed(2)}%</td><td className="px-5 py-3 font-semibold text-cyan-300">{row.robust_accuracy.toFixed(2)}%</td><td className="px-5 py-3 text-rose-300">{row.attack_success_rate.toFixed(2)}%</td></tr>)}</tbody>
          </table>
        </div>
      </section>

      <section className="mt-5 rounded-xl border border-amber-400/15 bg-amber-400/[0.04] p-4">
        <div className="flex gap-3"><Info className="mt-0.5 shrink-0 text-amber-300" size={17} /><p className="text-xs leading-5 text-slate-400">Ta zakładka prezentuje wyniki ewaluacji zapisane w plikach CSV. Nie uruchamia ponownie modelu ani nie ładuje wag .pth do pamięci — do tego potrzebny będzie osobny endpoint backendu.</p></div>
      </section>
    </>
  );
}


function EvaluationPage({ metrics }: { metrics: MetricsResponse }) {
  const [attack, setAttack] = useState<"FGSM" | "PGD">("FGSM");
  const rows = metrics.attack_comparison
    .filter((row) => row.attack === attack)
    .sort((a, b) => a.epsilon - b.epsilon || a.model.localeCompare(b.model));
  const epsilons = [...new Set(rows.map((row) => row.epsilon))].sort((a, b) => a - b);
  const chartData = epsilons.map((epsilon) => {
    const at = (model: string) => rows.find((row) => row.model === model && Math.abs(row.epsilon - epsilon) < 1e-8);
    return {
      epsilon: epsilon.toFixed(2),
      baseline: at("Baseline")?.robust_accuracy ?? null,
      fgsm: at("FGSM Defense")?.robust_accuracy ?? null,
      pgd: at("PGD Defense")?.robust_accuracy ?? null,
    };
  });
  const bestDefense = rows.filter((row) => row.model !== "Baseline").reduce<ApiAttackResult | null>((best, row) => !best || row.robust_accuracy > best.robust_accuracy ? row : best, null);
  const baseline = metrics.models.find((model) => model.model === "Baseline");
  const strongestEpsilon = epsilons[epsilons.length - 1];
  const strongestRows = rows.filter((row) => Math.abs(row.epsilon - strongestEpsilon) < 1e-8);

  return (
    <>
      <PageHeader eyebrow="Research Evaluation" title="Evaluation" description="Końcowa ocena odporności trzech modeli CNN na ataki adversarialne w zbiorze CIFAR-10." />
      <div className="mb-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard title="Test samples" value={metrics.test_samples.toLocaleString("en-US")} description={`${metrics.dataset} · niezależny zbiór testowy`} icon={Database} color="text-cyan-400" />
        <MetricCard title="Baseline clean accuracy" value={`${(baseline?.clean_accuracy ?? metrics.test_results.test_accuracy).toFixed(2)}%`} description="Dokładność bez perturbacji" icon={Target} color="text-violet-400" />
        <MetricCard title={`Best ${attack} robustness`} value={bestDefense ? `${bestDefense.robust_accuracy.toFixed(2)}%` : "N/A"} description={bestDefense ? `${bestDefense.model} · ε=${bestDefense.epsilon.toFixed(2)}` : "Brak danych"} icon={Shield} color="text-cyan-400" />
        <MetricCard title="Configurations" value={String(metrics.attack_comparison.length)} description="Wszystkie rekordy z końcowej ewaluacji" icon={FlaskConical} color="text-amber-400" />
      </div>

      <section className="mb-5 rounded-xl border border-white/[0.07] bg-[#101722] p-5">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <div><h2 className="font-semibold text-white">Robust accuracy by perturbation strength</h2><p className="mt-1 text-xs text-slate-500">Porównanie modeli dla wybranego ataku · wartości pobierane z API</p></div>
          <div className="flex rounded-lg border border-white/[0.08] bg-[#0b121d] p-1">
            {(["FGSM", "PGD"] as const).map((method) => <button key={method} onClick={() => setAttack(method)} className={`rounded-md px-4 py-2 text-xs font-semibold transition ${attack === method ? "bg-cyan-400/15 text-cyan-300" : "text-slate-400 hover:text-white"}`}>{method}</button>)}
          </div>
        </div>
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData}>
              <CartesianGrid stroke="#263244" strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="epsilon" stroke="#64748b" tick={{ fill: "#94a3b8", fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis domain={[0, 100]} stroke="#64748b" tick={{ fill: "#94a3b8", fontSize: 11 }} axisLine={false} tickLine={false} tickFormatter={(v) => `${v}%`} />
              <Tooltip contentStyle={{ background: "#111a27", border: "1px solid #334155", borderRadius: 8, color: "#fff" }} formatter={(v) => [v == null ? "Brak danych" : `${Number(v).toFixed(2)}%`, "Robust accuracy"]} labelFormatter={(label) => `Epsilon: ${label}`} />
              <Legend wrapperStyle={{ fontSize: 11, color: "#94a3b8" }} />
              <Line connectNulls={false} name="Baseline" type="monotone" dataKey="baseline" stroke="#94a3b8" strokeWidth={2} dot={{ r: 4 }} />
              <Line connectNulls={false} name="FGSM Defense" type="monotone" dataKey="fgsm" stroke="#22d3ee" strokeWidth={2.5} dot={{ r: 4 }} />
              <Line connectNulls={false} name="PGD Defense" type="monotone" dataKey="pgd" stroke="#a78bfa" strokeWidth={2.5} dot={{ r: 4 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <p className="mt-3 text-[10px] text-slate-600">Oś X: epsilon (siła perturbacji) · Oś Y: robust accuracy (%)</p>
      </section>

      <div className="mb-5 grid gap-5 xl:grid-cols-2">
        <section className="rounded-xl border border-white/[0.07] bg-[#101722] p-5">
          <h2 className="font-semibold text-white">Clean accuracy comparison</h2><p className="mt-1 text-xs text-slate-500">Dokładność modeli na oryginalnych obrazach</p>
          <div className="mt-4 h-64"><ResponsiveContainer width="100%" height="100%"><BarChart data={metrics.models.map((m) => ({ model: m.model.replace(" Defense", ""), accuracy: m.clean_accuracy }))}>
            <CartesianGrid stroke="#263244" strokeDasharray="3 3" vertical={false} /><XAxis dataKey="model" stroke="#64748b" tick={{ fill: "#94a3b8", fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis domain={[0, 100]} stroke="#64748b" tick={{ fill: "#94a3b8", fontSize: 10 }} tickFormatter={(v) => `${v}%`} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "#111a27", border: "1px solid #334155", borderRadius: 8, color: "#fff" }} formatter={(v) => [`${Number(v).toFixed(2)}%`, "Clean accuracy"]} /><Bar dataKey="accuracy" fill="#22d3ee" radius={[5, 5, 0, 0]} />
          </BarChart></ResponsiveContainer></div>
        </section>
        <section className="rounded-xl border border-white/[0.07] bg-[#101722] p-5">
          <h2 className="font-semibold text-white">Strongest tested perturbation</h2><p className="mt-1 text-xs text-slate-500">Robust accuracy przy najwyższej dostępnej wartości epsilon: {strongestEpsilon?.toFixed(2) ?? "N/A"}</p>
          <div className="mt-5 space-y-4">{strongestRows.map((row) => <div key={row.model}>
            <div className="mb-2 flex items-center justify-between text-sm"><span className="text-slate-300">{row.model}</span><span className="font-semibold tabular-nums text-cyan-300">{row.robust_accuracy.toFixed(2)}%</span></div>
            <div className="h-2 overflow-hidden rounded-full bg-[#0b121d]"><div className="h-full rounded-full bg-cyan-400" style={{ width: `${Math.max(0, Math.min(100, row.robust_accuracy))}%` }} /></div>
          </div>)}</div>
          <p className="mt-5 text-xs leading-5 text-slate-500">Wartości pokazują odsetek wszystkich obrazów testowych poprawnie sklasyfikowanych po zastosowaniu ataku.</p>
        </section>
      </div>

      <section className="mb-5 overflow-hidden rounded-xl border border-white/[0.07] bg-[#101722]">
        <div className="border-b border-white/[0.07] p-5"><h2 className="font-semibold text-white">Detailed evaluation results</h2><p className="mt-1 text-xs text-slate-500">{rows.length} rekordów · {attack} · {metrics.test_samples.toLocaleString("en-US")} próbek testowych</p></div>
        <div className="overflow-x-auto"><table className="w-full min-w-[760px] text-left text-sm"><thead className="bg-white/[0.025] text-xs text-slate-500"><tr><th className="px-5 py-3 font-medium">Model</th><th className="px-5 py-3 font-medium">Epsilon</th><th className="px-5 py-3 font-medium">Clean accuracy</th><th className="px-5 py-3 font-medium">Robust accuracy</th><th className="px-5 py-3 font-medium">Attack success rate</th></tr></thead><tbody>{rows.map((row) => <tr key={`${row.model}-${row.attack}-${row.epsilon}`} className="border-t border-white/[0.05]"><td className="px-5 py-3 text-slate-200">{row.model}</td><td className="px-5 py-3 font-mono text-slate-400">{row.epsilon.toFixed(2)}</td><td className="px-5 py-3 text-slate-300">{row.clean_accuracy.toFixed(2)}%</td><td className="px-5 py-3 font-semibold text-cyan-300">{row.robust_accuracy.toFixed(2)}%</td><td className="px-5 py-3 text-rose-300">{row.attack_success_rate.toFixed(2)}%</td></tr>)}</tbody></table></div>
      </section>

      <section className="rounded-xl border border-cyan-400/15 bg-cyan-400/[0.035] p-5">
        <h2 className="mb-3 flex items-center gap-2 font-semibold text-white"><Info size={17} className="text-cyan-300" /> Jak interpretować metryki?</h2>
        <div className="grid gap-4 md:grid-cols-3"><div><p className="text-sm font-semibold text-cyan-300">Clean accuracy</p><p className="mt-1 text-xs leading-5 text-slate-400">Odsetek poprawnych predykcji dla oryginalnych, niezmodyfikowanych obrazów.</p></div><div><p className="text-sm font-semibold text-cyan-300">Robust accuracy</p><p className="mt-1 text-xs leading-5 text-slate-400">Odsetek wszystkich obrazów testowych poprawnie sklasyfikowanych po ataku.</p></div><div><p className="text-sm font-semibold text-rose-300">Attack success rate</p><p className="mt-1 text-xs leading-5 text-slate-400">Odsetek początkowo poprawnych predykcji, które atak zmienił na błędne.</p></div></div>
        <p className="mt-4 border-t border-white/[0.06] pt-3 text-[11px] leading-5 text-slate-500">Ważne: ASR ma inny mianownik niż robust accuracy — liczony jest tylko dla próbek poprawnie sklasyfikowanych przed atakiem.</p>
      </section>
    </>
  );
}

function AttacksLabPage() {
  const [model, setModel] = useState("baseline");
  const [attack, setAttack] = useState<"FGSM" | "PGD">("PGD");
  const [epsilon, setEpsilon] = useState("0.01");
  const [sampleCount, setSampleCount] = useState("1000");
  const [alpha, setAlpha] = useState("0.0025");
  const [steps, setSteps] = useState("10");
  const [randomStart, setRandomStart] = useState(true);
  const [seed, setSeed] = useState("42");
  const [result, setResult] = useState<AttackRunResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Domyślna alpha = epsilon / 4, tak jak w ewaluacji modeli. Bez tego atak
  // z dużym epsilon i małą alpha nie dociera do granicy perturbacji.
  const changeEpsilon = (value: string) => {
    setEpsilon(value);
    if (Number(value) > 0) setAlpha(String(Number((Number(value) / 4).toFixed(6))));
  };

  const runAttack = async () => {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const response = await fetch(`${API_BASE_URL}/api/attacks/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({
          model,
          attack,
          epsilon: Number(epsilon),
          sample_count: Number(sampleCount),
          seed: Number(seed),
          ...(attack === "PGD" ? {
            alpha: Number(alpha),
            steps: Number(steps),
            random_start: randomStart,
          } : {}),
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        const detail = Array.isArray(data.detail)
          ? data.detail.map((item: { msg?: string }) => item.msg).filter(Boolean).join("; ")
          : data.detail;
        throw new Error(typeof detail === "string" && detail ? detail : `Attack failed (${response.status})`);
      }
      setResult(data as AttackRunResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Nie udało się wykonać ataku.");
    } finally {
      setLoading(false);
    }
  };

  const inputClass = "mt-2 w-full rounded-lg border border-white/10 bg-[#0b121d] px-3 py-3 text-sm text-white outline-none focus:border-cyan-400";
  const validEpsilon = Number.isFinite(Number(epsilon)) && Number(epsilon) > 0 && Number(epsilon) <= 0.08;
  const validSamples = Number.isInteger(Number(sampleCount)) && Number(sampleCount) >= 1 && Number(sampleCount) <= 10000;
  const validSeed = seed !== "" && Number.isInteger(Number(seed)) && Number(seed) >= 0 && Number(seed) <= 4294967295;
  const validAlpha = Number(alpha) > 0 && Number(alpha) <= Number(epsilon);
  const validSteps = Number.isInteger(Number(steps)) && Number(steps) >= 1 && Number(steps) <= 50;
  const validPgd = attack !== "PGD" || (validAlpha && validSteps);

  return (
    <>
      <PageHeader eyebrow="Adversarial Testing Environment" title="Attacks Lab" description="Konfiguruj i uruchamiaj ataki adversarialne na wytrenowanych modelach CNN." />
      <div className="grid gap-5 xl:grid-cols-[0.9fr_1.1fr]">
        <section className="rounded-xl border border-white/[0.07] bg-[#101722] p-6">
          <div className="mb-6 flex items-center gap-3">
            <div className="rounded-lg bg-rose-400/10 p-3 text-rose-400"><ShieldAlert size={22} /></div>
            <div><h2 className="font-semibold text-white">Attack configuration</h2><p className="text-xs text-slate-500">Parametry eksperymentu</p></div>
          </div>
          <div className="space-y-5">
            <div><label className="text-xs font-medium text-slate-400">Model</label>
              <select className={inputClass} value={model} onChange={(e) => setModel(e.target.value)}>
                <option value="baseline">Baseline CNN</option>
                <option value="fgsm_defense">FGSM Defense</option>
                <option value="pgd_defense">PGD Defense</option>
              </select>
            </div>
            <div><label className="text-xs font-medium text-slate-400">Attack method</label>
              <div className="mt-2 grid grid-cols-2 gap-3">
                {(["FGSM", "PGD"] as const).map((method) => (
                  <button key={method} onClick={() => setAttack(method)} className={`rounded-lg border px-4 py-3 text-sm font-semibold transition ${attack === method ? "border-cyan-400/40 bg-cyan-400/10 text-cyan-300" : "border-white/10 bg-[#0b121d] text-slate-400 hover:border-white/20"}`}>{method}</button>
                ))}
              </div>
            </div>
            <div><label className="text-xs font-medium text-slate-400">Epsilon (ε)</label>
              <input className={inputClass} type="number" min="0.001" max="0.08" step="0.001" value={epsilon} onChange={(e) => changeEpsilon(e.target.value)} />
              <p className="mt-1 text-[11px] text-slate-600">Maksymalna siła perturbacji (0.08).</p>
            </div>
            <div><label className="text-xs font-medium text-slate-400">Sample count</label>
              <select className={inputClass} value={sampleCount} onChange={(e) => setSampleCount(e.target.value)}>
                <option value="128">128 — szybki test</option>
                <option value="1000">1 000 — standardowy eksperyment</option>
                <option value="5000">5 000 — dokładniejsza analiza</option>
                <option value="10000">10 000 — pełny zbiór testowy</option>
              </select>
              <p className="mt-1 text-[11px] text-slate-600">CIFAR-10 zawiera 10 000 obrazów w zbiorze testowym. Większa liczba próbek wydłuża czas ataku.</p>
            </div>
            {attack === "PGD" && <>
              <div><label className="text-xs font-medium text-slate-400">Alpha (α)</label><input className={inputClass} type="number" min="0.0001" step="0.0001" value={alpha} onChange={(e) => setAlpha(e.target.value)} /><p className={`mt-1 text-[11px] ${validAlpha ? "text-slate-600" : "text-rose-300"}`}>Domyślnie ε / 4. Alpha nie może być większa niż epsilon.</p></div>
              <div><label className="text-xs font-medium text-slate-400">Iterations (steps)</label><input className={inputClass} type="number" min="1" max="50" step="1" value={steps} onChange={(e) => setSteps(e.target.value)} /><p className={`mt-1 text-[11px] ${validSteps ? "text-slate-600" : "text-rose-300"}`}>Od 1 do 50 kroków.</p></div>
              <label className="flex cursor-pointer items-center gap-3 text-sm text-slate-300"><input type="checkbox" checked={randomStart} onChange={(e) => setRandomStart(e.target.checked)} className="h-4 w-4 accent-cyan-400" />Random start</label>
              <div><label className="text-xs font-medium text-slate-400">Seed</label><input className={inputClass} type="number" min="0" step="1" value={seed} onChange={(e) => setSeed(e.target.value)} /><p className="mt-1 text-[11px] text-slate-600">Ziarno losowego startu PGD.</p></div>
            </>}
            {error && <div className="rounded-lg border border-rose-400/20 bg-rose-400/5 p-3 text-sm text-rose-300">{error}</div>}
            <button onClick={runAttack} disabled={loading || !validEpsilon || !validSamples || !validPgd || !validSeed} className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-3 text-sm font-semibold text-[#06111b] transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50">
              {loading ? <><Activity size={17} className="animate-spin" />Running attack...</> : <><Zap size={17} />Execute attack</>}
            </button>
            <p className="text-center text-[10px] text-slate-600">Inference device is selected automatically by backend · CIFAR-10</p>
          </div>
        </section>

        <section className="rounded-xl border border-white/[0.07] bg-[#101722] p-6">
          <div className="mb-6 flex items-center gap-3"><div className="rounded-lg bg-cyan-400/10 p-3 text-cyan-400"><ChartNoAxesCombined size={22} /></div><div><h2 className="font-semibold text-white">Attack results</h2><p className="text-xs text-slate-500">Wyniki zwrócone przez backend</p></div></div>
          {!result && !loading && <div className="flex min-h-[350px] flex-col items-center justify-center text-center"><FlaskConical size={42} className="text-slate-700" /><h3 className="mt-4 font-medium text-slate-300">No experiment results</h3><p className="mt-2 max-w-xs text-xs leading-5 text-slate-500">Skonfiguruj atak i wybierz Execute attack, aby uruchomić rzeczywisty eksperyment.</p></div>}
          {loading && <div className="flex min-h-[350px] flex-col items-center justify-center text-center"><Activity size={35} className="animate-spin text-cyan-400" /><p className="mt-4 text-sm text-slate-300">Model is processing adversarial samples...</p><p className="mt-2 text-xs text-slate-500">Oczekiwanie na odpowiedź FastAPI</p></div>}
          {result && <div className="space-y-5">
            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-lg bg-[#0b121d] p-4"><p className="text-xs text-slate-500">Clean accuracy</p><p className="mt-2 text-2xl font-semibold text-white">{result.clean_accuracy.toFixed(2)}%</p></div>
              <div className="rounded-lg bg-[#0b121d] p-4"><p className="text-xs text-slate-500">Robust accuracy</p><p className="mt-2 text-2xl font-semibold text-cyan-300">{result.robust_accuracy.toFixed(2)}%</p></div>
              <div className="rounded-lg bg-[#0b121d] p-4"><p className="text-xs text-slate-500">Attack success rate</p><p className="mt-2 text-2xl font-semibold text-rose-300">{result.attack_success_rate.toFixed(2)}%</p></div>
              <div className="rounded-lg bg-[#0b121d] p-4"><p className="text-xs text-slate-500">Execution time</p><p className="mt-2 text-2xl font-semibold text-white">{result.elapsed_seconds.toFixed(3)} s</p></div>
            </div>
            {result.saved_to_history && <div className="rounded-lg border border-emerald-400/20 bg-emerald-400/[0.05] px-4 py-3 text-xs text-emerald-300"><CheckCircle2 size={15} className="mr-2 inline" />Experiment #{result.experiment_id} automatically saved to history.</div>}
            <div className="rounded-lg border border-white/[0.06] p-4"><h3 className="mb-3 text-sm font-semibold text-white">Experiment details</h3>
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div><p className="text-slate-500">Model</p><p className="mt-1 text-slate-200">{result.model}</p></div>
                <div><p className="text-slate-500">Attack</p><p className="mt-1 text-slate-200">{result.attack}</p></div>
                <div><p className="text-slate-500">Epsilon</p><p className="mt-1 text-slate-200">{result.epsilon}</p></div>
                <div><p className="text-slate-500">Samples evaluated</p><p className="mt-1 text-slate-200">{result.samples_evaluated}</p></div>
                <div><p className="text-slate-500">Device</p><p className="mt-1 text-slate-200">{result.device}</p></div>
                <div><p className="text-slate-500">Successful attacks</p><p className="mt-1 text-slate-200">{result.successful_attacks}</p></div>
                {result.attack === "PGD" && <>
                  <div><p className="text-slate-500">Alpha / steps</p><p className="mt-1 text-slate-200">{result.alpha} / {result.steps}</p></div>
                  <div><p className="text-slate-500">Seed</p><p className="mt-1 text-slate-200">{result.seed}</p></div>
                </>}
              </div>
            </div>
            <div><h3 className="mb-3 text-sm font-semibold text-white">Adversarial example</h3>
              <div className="grid grid-cols-2 gap-3">
                <div><img src={result.example.clean_image} alt="Original CIFAR-10 image" className="aspect-square w-full rounded-lg border border-white/10 object-contain" /><p className="mt-2 text-center text-xs text-slate-400">Original</p></div>
                <div><img src={result.example.adversarial_image} alt="Adversarial CIFAR-10 image" className="aspect-square w-full rounded-lg border border-white/10 object-contain" /><p className="mt-2 text-center text-xs text-slate-400">Adversarial</p></div>
              </div>
              <div className="mt-3 rounded-lg bg-[#0b121d] p-3 text-xs">
                <p className="text-slate-500">True label: <span className="text-white">{result.example.true_label}</span></p>
                <p className="mt-1 text-slate-500">Clean prediction: <span className="text-white">{result.example.clean_prediction}</span></p>
                <p className="mt-1 text-slate-500">Adversarial prediction: <span className="text-white">{result.example.adversarial_prediction}</span></p>
                <p className="mt-2 text-slate-400">{describeExample(result.example)}</p>
              </div>
            </div>
            <p className="text-[10px] leading-5 text-slate-600">{result.metric_definition}</p>
          </div>}
        </section>
      </div>
    </>
  );
}

function DefenseTrainingPage() {
  const [history, setHistory] = useState<TrainingHistoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedModel, setSelectedModel] = useState<"baseline" | "fgsm" | "pgd">("fgsm");
  const [chartMetric, setChartMetric] = useState<"accuracy" | "loss">("accuracy");

  useEffect(() => {
    let active = true;
    const loadHistory = async () => {
      try {
        setLoading(true);
        const response = await fetch(`${API_BASE_URL}/api/training-history`);
        if (!response.ok) {
          const body = await response.json().catch(() => null);
          throw new Error(body?.detail ?? `Training history request failed (${response.status})`);
        }
        const data: TrainingHistoryResponse = await response.json();
        if (data.status !== "success") throw new Error("API returned an unsuccessful training history response");
        if (active) {
          setHistory(data);
          setError(null);
        }
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : "Could not load training histories");
      } finally {
        if (active) setLoading(false);
      }
    };
    loadHistory();
    return () => { active = false; };
  }, []);

  const selectedHistory = history?.histories[selectedModel];
  const chartData = useMemo<TrainingChartPoint[]>(() => {
    if (!selectedHistory) return [];

    if (selectedModel === "baseline") {
      const baseline = selectedHistory as BaselineTrainingHistory;
      return baseline.train_loss.map((trainLoss, index) => ({
        epoch: index + 1,
        train: chartMetric === "loss"
          ? trainLoss
          : baseline.train_accuracy[index] ?? 0,
        validation: chartMetric === "loss"
          ? baseline.val_loss[index] ?? 0
          : baseline.val_accuracy[index] ?? 0,
      }));
    }

    const adversarial = selectedHistory as AdversarialTrainingEpoch[];
    return adversarial.map((row) => ({
      epoch: row.epoch,
      train: chartMetric === "loss"
        ? row.train_loss
        : (selectedModel === "fgsm"
            ? row.train_accuracy ?? 0
            : row.train_adversarial_accuracy ?? 0),
      validation: chartMetric === "loss" ? row.val_loss : row.val_robust_accuracy,
      ...(chartMetric === "accuracy" ? { clean: row.val_clean_accuracy } : {}),
    }));
  }, [selectedHistory, selectedModel, chartMetric]);

  const baseline = history?.histories.baseline;
  const fgsm = history?.histories.fgsm;
  const pgd = history?.histories.pgd;
  const maxOf = (values: number[]) => Math.max(...values);
  const fgsmBest = fgsm ? maxOf(fgsm.map((row) => row.val_robust_accuracy)) : null;
  const pgdBest = pgd ? maxOf(pgd.map((row) => row.val_robust_accuracy)) : null;
  const baselineBest = baseline ? maxOf(baseline.val_accuracy) : null;

  if (loading) {
    return <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-8 text-sm text-slate-400">Loading training histories from the backend...</div>;
  }
  if (error || !history) {
    return (
      <>
        <PageHeader eyebrow="Model Defense" title="Defense & Training" description="Historia uczenia modeli bazowego i modeli adversarialnie odpornych." />
        <div className="rounded-xl border border-rose-400/20 bg-rose-400/[0.05] p-5 text-sm text-rose-300">
          Nie udało się pobrać historii treningu: {error ?? "Brak danych"}.
          <p className="mt-2 text-xs text-slate-400">Sprawdź endpoint /api/training-history oraz obecność plików JSON w results/metrics/.</p>
        </div>
      </>
    );
  }

  return (
    <>
      <PageHeader eyebrow="Model Defense" title="Defense & Training" description="Porównanie przebiegu uczenia CNN bazowego oraz modeli trenowanych z przykładami adversarialnymi." />

      <div className="mb-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard title="Training epochs" value={String(history.epochs)} description="Liczba epok w zapisanych historiach" icon={Activity} color="text-cyan-400" />
        <MetricCard title="Baseline best validation" value={`${baselineBest?.toFixed(2) ?? "N/A"}%`} description="Validation accuracy · baseline" icon={Target} color="text-slate-300" />
        <MetricCard title="FGSM best robust validation" value={`${fgsmBest?.toFixed(2) ?? "N/A"}%`} description="Best validation robust accuracy" icon={Shield} color="text-cyan-400" />
        <MetricCard title="PGD best robust validation" value={`${pgdBest?.toFixed(2) ?? "N/A"}%`} description="Best validation robust accuracy" icon={ShieldAlert} color="text-violet-400" />
      </div>

      <section className="mb-6 rounded-xl border border-white/[0.07] bg-[#101722] p-5">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-semibold text-white">Training history by epoch</h2>
            <p className="mt-1 text-xs text-slate-500">Rzeczywiste wartości zapisane podczas treningu i walidacji</p>
          </div>
          <div className="flex flex-wrap gap-2">
            {([{ id: "baseline", label: "Baseline" }, { id: "fgsm", label: "FGSM Defense" }, { id: "pgd", label: "PGD Defense" }] as const).map((item) => (
              <button key={item.id} onClick={() => setSelectedModel(item.id)} className={`rounded-lg border px-3 py-2 text-xs font-semibold ${selectedModel === item.id ? "border-cyan-400/30 bg-cyan-400/10 text-cyan-300" : "border-white/[0.08] text-slate-400 hover:text-white"}`}>{item.label}</button>
            ))}
          </div>
        </div>
        <div className="mb-4 flex gap-2">
          <button onClick={() => setChartMetric("accuracy")} className={`rounded-md px-3 py-1.5 text-xs ${chartMetric === "accuracy" ? "bg-cyan-400/15 text-cyan-300" : "bg-white/[0.04] text-slate-400"}`}>Accuracy</button>
          <button onClick={() => setChartMetric("loss")} className={`rounded-md px-3 py-1.5 text-xs ${chartMetric === "loss" ? "bg-cyan-400/15 text-cyan-300" : "bg-white/[0.04] text-slate-400"}`}>Loss</button>
        </div>
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData}>
              <CartesianGrid stroke="#263244" strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="epoch" stroke="#64748b" tick={{ fill: "#94a3b8", fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis domain={chartMetric === "accuracy" ? [0, 100] : ["auto", "auto"]} stroke="#64748b" tick={{ fill: "#94a3b8", fontSize: 11 }} axisLine={false} tickLine={false} tickFormatter={(value) => chartMetric === "accuracy" ? `${value}%` : Number(value).toFixed(2)} />
              <Tooltip contentStyle={{ background: "#111a27", border: "1px solid #334155", borderRadius: 8, color: "#fff" }} formatter={(value, name) => [`${Number(value).toFixed(2)}${chartMetric === "accuracy" ? "%" : ""}`, name]} labelFormatter={(label) => `Epoch: ${label}`} />
              <Legend wrapperStyle={{ fontSize: 11, color: "#94a3b8" }} />
              <Line type="monotone" dataKey="train" name={chartMetric === "loss" ? "Train loss" : selectedModel === "pgd" ? "Train adversarial accuracy" : "Train accuracy"} stroke="#22d3ee" strokeWidth={2.5} dot={{ r: 3 }} />
              <Line type="monotone" dataKey="validation" name={chartMetric === "loss" ? "Validation loss" : selectedModel === "baseline" ? "Validation accuracy" : "Validation robust accuracy"} stroke="#a78bfa" strokeWidth={2.5} dot={{ r: 3 }} />
              {selectedModel !== "baseline" && chartMetric === "accuracy" && <Line type="monotone" dataKey="clean" name="Validation clean accuracy" stroke="#fbbf24" strokeWidth={2} strokeDasharray="5 4" dot={{ r: 2 }} />}
            </LineChart>
          </ResponsiveContainer>
        </div>
        <p className="mt-3 text-[10px] text-slate-600">X: numer epoki · Accuracy: procent · Loss: wartość funkcji straty</p>
      </section>

      <div className="mb-6 grid gap-5 xl:grid-cols-2">
        <section className="rounded-xl border border-white/[0.07] bg-[#101722] p-5">
          <h2 className="font-semibold text-white">Adversarial defense methods</h2>
          <p className="mt-1 text-xs text-slate-500">Parametry potwierdzone w eksperymentach projektu</p>
          <div className="mt-5 space-y-4">
            <div className="rounded-lg border border-cyan-400/15 bg-cyan-400/[0.04] p-4">
              <div className="flex items-center justify-between"><h3 className="font-semibold text-cyan-300">FGSM Adversarial Training</h3><span className="text-xs text-slate-500">ε = 0.01</span></div>
              <p className="mt-2 text-xs leading-5 text-slate-400">Trening z wykorzystaniem przykładów adversarialnych generowanych metodą FGSM.</p>
              <div className="mt-3 grid grid-cols-2 gap-3 text-xs"><div><span className="text-slate-500">Epochs</span><p className="mt-1 text-white">15</p></div><div><span className="text-slate-500">Optimizer</span><p className="mt-1 text-white">Adam</p></div><div><span className="text-slate-500">Learning rate</span><p className="mt-1 text-white">0.001</p></div><div><span className="text-slate-500">Best val robust</span><p className="mt-1 text-white">{fgsmBest?.toFixed(2)}%</p></div></div>
            </div>
            <div className="rounded-lg border border-violet-400/15 bg-violet-400/[0.04] p-4">
              <div className="flex items-center justify-between"><h3 className="font-semibold text-violet-300">PGD Adversarial Training</h3><span className="text-xs text-slate-500">ε = 0.01</span></div>
              <p className="mt-2 text-xs leading-5 text-slate-400">Trening z przykładami generowanymi iteracyjnie metodą PGD.</p>
              <div className="mt-3 grid grid-cols-2 gap-3 text-xs"><div><span className="text-slate-500">Epochs</span><p className="mt-1 text-white">15</p></div><div><span className="text-slate-500">PGD steps</span><p className="mt-1 text-white">10</p></div><div><span className="text-slate-500">Alpha</span><p className="mt-1 text-white">0.0025</p></div><div><span className="text-slate-500">Best val robust</span><p className="mt-1 text-white">{pgdBest?.toFixed(2)}%</p></div></div>
            </div>
          </div>
        </section>

        <section className="rounded-xl border border-white/[0.07] bg-[#101722] p-5">
          <h2 className="font-semibold text-white">Training outcome comparison</h2>
          <p className="mt-1 text-xs text-slate-500">Najlepsza dokładność walidacyjna / odporność walidacyjna</p>
          <div className="mt-5 space-y-5">
            <div><div className="mb-2 flex justify-between text-xs"><span className="text-slate-300">Baseline validation accuracy</span><b className="text-white">{baselineBest?.toFixed(2)}%</b></div><div className="h-2 rounded-full bg-[#0b121d]"><div className="h-2 rounded-full bg-slate-400" style={{ width: `${baselineBest ?? 0}%` }} /></div></div>
            <div><div className="mb-2 flex justify-between text-xs"><span className="text-slate-300">FGSM best validation robust</span><b className="text-cyan-300">{fgsmBest?.toFixed(2)}%</b></div><div className="h-2 rounded-full bg-[#0b121d]"><div className="h-2 rounded-full bg-cyan-400" style={{ width: `${fgsmBest ?? 0}%` }} /></div></div>
            <div><div className="mb-2 flex justify-between text-xs"><span className="text-slate-300">PGD best validation robust</span><b className="text-violet-300">{pgdBest?.toFixed(2)}%</b></div><div className="h-2 rounded-full bg-[#0b121d]"><div className="h-2 rounded-full bg-violet-400" style={{ width: `${pgdBest ?? 0}%` }} /></div></div>
          </div>
          <div className="mt-6 rounded-lg border border-white/[0.06] bg-[#0b121d] p-4 text-xs leading-5 text-slate-400">
            Uwaga: wartości w tym panelu pochodzą z historii treningu i walidacji. Końcowe wyniki na zbiorze testowym są prezentowane osobno w zakładce Evaluation.
          </div>
        </section>
      </div>

      <section className="overflow-hidden rounded-xl border border-white/[0.07] bg-[#101722]">
        <div className="border-b border-white/[0.07] p-5"><h2 className="font-semibold text-white">Epoch details</h2><p className="mt-1 text-xs text-slate-500">Historia wybranego modelu · {history.epochs} epok</p></div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-white/[0.025] text-slate-500"><tr><th className="px-4 py-3">Epoch</th><th className="px-4 py-3">Train loss</th><th className="px-4 py-3">Train accuracy</th><th className="px-4 py-3">Val loss</th><th className="px-4 py-3">Val clean accuracy</th><th className="px-4 py-3">Val robust accuracy</th></tr></thead>
            <tbody>{(selectedModel === "baseline" ? Array.from({ length: baseline!.train_loss.length }, (_, i) => ({ epoch: i + 1, train_loss: baseline!.train_loss[i], train_acc: baseline!.train_accuracy[i], val_loss: baseline!.val_loss[i], clean: baseline!.val_accuracy[i], robust: null as number | null })) : (selectedHistory as AdversarialTrainingEpoch[]).map((row) => ({ epoch: row.epoch, train_loss: row.train_loss, train_acc: row.train_accuracy ?? row.train_adversarial_accuracy ?? null, val_loss: row.val_loss, clean: row.val_clean_accuracy, robust: row.val_robust_accuracy }))).map((row) => (
              <tr key={row.epoch} className="border-t border-white/[0.05] text-slate-300"><td className="px-4 py-3">{row.epoch}</td><td className="px-4 py-3 tabular-nums">{row.train_loss.toFixed(4)}</td><td className="px-4 py-3 tabular-nums">{row.train_acc == null ? "—" : `${row.train_acc.toFixed(2)}%`}</td><td className="px-4 py-3 tabular-nums">{row.val_loss.toFixed(4)}</td><td className="px-4 py-3 tabular-nums">{row.clean.toFixed(2)}%</td><td className="px-4 py-3 tabular-nums">{row.robust == null ? "—" : `${row.robust.toFixed(2)}%`}</td></tr>
            ))}</tbody>
          </table>
        </div>
      </section>
    </>
  );
}

function ExperimentsPage() {
  const [records, setRecords] = useState<ExperimentRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [deletingId, setDeletingId] = useState<number | null>(null);

  const loadExperiments = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/api/experiments`);
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${response.status})`);
      setRecords((data as ExperimentsResponse).experiments);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Nie udało się pobrać historii eksperymentów.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let cancelled = false;

    const fetchExperiments = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/api/experiments`);
        const data = await response.json();
        if (!response.ok) {
          throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${response.status})`);
        }
        if (!cancelled) {
          setRecords((data as ExperimentsResponse).experiments);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Nie udało się pobrać historii eksperymentów.");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    void fetchExperiments();
    return () => { cancelled = true; };
  }, []);

  const toggleSelected = (id: number) => {
    setSelectedIds((current) => current.includes(id)
      ? current.filter((item) => item !== id)
      : current.length < 2 ? [...current, id] : [current[1], id]);
  };

  const removeExperiment = async (id: number) => {
    setDeletingId(id);
    setError(null);
    try {
      const response = await fetch(`${API_BASE_URL}/api/experiments/${id}`, { method: "DELETE" });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Delete failed (${response.status})`);
      setRecords((current) => current.filter((item) => item.id !== id));
      setSelectedIds((current) => current.filter((item) => item !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Nie udało się usunąć eksperymentu.");
    } finally {
      setDeletingId(null);
    }
  };

  const selectedRecords = selectedIds.map((id) => records.find((item) => item.id === id)).filter((item): item is ExperimentRecord => Boolean(item));
  const comparisonDelta = selectedRecords.length === 2
    ? selectedRecords[1].robust_accuracy - selectedRecords[0].robust_accuracy
    : null;

  const formatDate = (value: string) => {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? value : date.toLocaleString("pl-PL");
  };

  return (
    <>
      <PageHeader eyebrow="Research history" title="Experiments" description="Trwała historia uruchomionych ataków adversarialnych i ich wyników. Każdy udany test jest zapisywany automatycznie w bazie SQLite." />

      <div className="mb-5 grid gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-5"><p className="text-xs text-slate-500">Saved experiments</p><p className="mt-2 text-2xl font-semibold text-white">{records.length}</p><p className="mt-1 text-[11px] text-slate-600">Wszystkie zapisane uruchomienia</p></div>
        <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-5"><p className="text-xs text-slate-500">FGSM runs</p><p className="mt-2 text-2xl font-semibold text-cyan-300">{records.filter((item) => item.attack === "FGSM").length}</p><p className="mt-1 text-[11px] text-slate-600">Eksperymenty metodą FGSM</p></div>
        <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-5"><p className="text-xs text-slate-500">PGD runs</p><p className="mt-2 text-2xl font-semibold text-violet-300">{records.filter((item) => item.attack === "PGD").length}</p><p className="mt-1 text-[11px] text-slate-600">Eksperymenty metodą PGD</p></div>
      </div>

      <section className="mb-5 overflow-hidden rounded-xl border border-white/[0.07] bg-[#101722]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.07] p-5">
          <div><h2 className="font-semibold text-white">Experiment history</h2><p className="mt-1 text-xs text-slate-500">Wybierz maksymalnie dwa rekordy, aby porównać robust accuracy.</p></div>
          <button onClick={() => { setLoading(true); setError(null); void loadExperiments(); }} disabled={loading} className="flex items-center gap-2 rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:bg-white/[0.04] disabled:opacity-50"><RefreshCw size={14} className={loading ? "animate-spin" : ""} />Refresh</button>
        </div>
        {error && <div className="m-5 rounded-lg border border-rose-400/20 bg-rose-400/5 p-3 text-sm text-rose-300">{error}</div>}
        {loading ? <div className="p-8 text-center text-sm text-slate-500">Loading experiment history...</div> : records.length === 0 ? (
          <div className="flex flex-col items-center px-6 py-14 text-center"><FlaskConical size={38} className="text-slate-700" /><h3 className="mt-4 font-medium text-slate-300">No saved experiments yet</h3><p className="mt-2 max-w-md text-xs leading-5 text-slate-500">Uruchom atak w zakładce Attacks Lab. Po otrzymaniu poprawnej odpowiedzi backend automatycznie zapisze konfigurację i metryki w bazie SQLite.</p></div>
        ) : (
          <div className="overflow-x-auto"><table className="w-full min-w-[1120px] text-left text-xs"><thead className="bg-white/[0.025] text-slate-500"><tr><th className="px-4 py-3 font-medium">Compare</th><th className="px-4 py-3 font-medium">Date</th><th className="px-4 py-3 font-medium">Model</th><th className="px-4 py-3 font-medium">Attack</th><th className="px-4 py-3 font-medium">ε</th><th className="px-4 py-3 font-medium">Samples</th><th className="px-4 py-3 font-medium">Clean acc.</th><th className="px-4 py-3 font-medium">Robust acc.</th><th className="px-4 py-3 font-medium">ASR</th><th className="px-4 py-3 font-medium">Time</th><th className="px-4 py-3 font-medium">Action</th></tr></thead><tbody>{records.map((item) => <tr key={item.id} className="border-t border-white/[0.05] text-slate-300"><td className="px-4 py-3"><input aria-label={`Select experiment ${item.id} for comparison`} type="checkbox" checked={selectedIds.includes(item.id)} onChange={() => toggleSelected(item.id)} className="h-4 w-4 accent-cyan-400" /></td><td className="whitespace-nowrap px-4 py-3 text-slate-400">{formatDate(item.created_at)}</td><td className="px-4 py-3">{item.model}</td><td className="px-4 py-3"><span className={item.attack === "FGSM" ? "text-cyan-300" : "text-violet-300"}>{item.attack}</span></td><td className="px-4 py-3 font-mono">{item.epsilon.toFixed(3)}</td><td className="px-4 py-3">{item.samples_evaluated.toLocaleString("pl-PL")}</td><td className="px-4 py-3">{item.clean_accuracy.toFixed(2)}%</td><td className="px-4 py-3 font-semibold text-cyan-300">{item.robust_accuracy.toFixed(2)}%</td><td className="px-4 py-3 text-rose-300">{item.attack_success_rate.toFixed(2)}%</td><td className="px-4 py-3">{item.elapsed_seconds.toFixed(3)} s</td><td className="px-4 py-3"><button onClick={() => void removeExperiment(item.id)} disabled={deletingId === item.id} title="Delete experiment" className="rounded-md p-2 text-slate-500 hover:bg-rose-400/10 hover:text-rose-300 disabled:opacity-40"><Trash2 size={15} /></button></td></tr>)}</tbody></table></div>
        )}
      </section>

      {selectedRecords.length === 2 && <section className="rounded-xl border border-cyan-400/15 bg-cyan-400/[0.035] p-5">
        <h2 className="mb-3 flex items-center gap-2 font-semibold text-white"><CalendarClock size={17} className="text-cyan-300" />Experiment comparison</h2>
        <div className="grid gap-4 md:grid-cols-2"><div className="rounded-lg bg-[#0b121d] p-4"><p className="text-xs text-slate-500">Experiment #{selectedRecords[0].id}</p><p className="mt-1 text-sm text-white">{selectedRecords[0].model} · {selectedRecords[0].attack}</p><p className="mt-3 text-2xl font-semibold text-cyan-300">{selectedRecords[0].robust_accuracy.toFixed(2)}%</p><p className="text-[11px] text-slate-500">Robust accuracy</p></div><div className="rounded-lg bg-[#0b121d] p-4"><p className="text-xs text-slate-500">Experiment #{selectedRecords[1].id}</p><p className="mt-1 text-sm text-white">{selectedRecords[1].model} · {selectedRecords[1].attack}</p><p className="mt-3 text-2xl font-semibold text-cyan-300">{selectedRecords[1].robust_accuracy.toFixed(2)}%</p><p className="text-[11px] text-slate-500">Robust accuracy</p></div></div>
        <p className="mt-4 text-sm text-slate-300">Różnica robust accuracy (drugi − pierwszy): <strong className={comparisonDelta !== null && comparisonDelta >= 0 ? "text-emerald-300" : "text-rose-300"}>{comparisonDelta !== null && comparisonDelta > 0 ? "+" : ""}{comparisonDelta?.toFixed(2)} p.p.</strong></p>
        <p className="mt-2 text-[11px] leading-5 text-slate-500">Porównanie ma charakter opisowy. Upewnij się, że eksperymenty używały porównywalnych ataków, wartości epsilon i liczby próbek.</p>
      </section>}
    </>
  );
}


type SettingsResponse = {
  status: string;
  application: string;
  api_version: string;
  python_version: string;
  platform: string;
  torch_version: string | null;
  compute_device: string;
  dataset: { name: string; directory: string; available: boolean };
  models: { name: string; path: string; available: boolean }[];
  experiments_database: { path: string; exists: boolean };
};

function StatusRow({ label, available, detail }: { label: string; available: boolean; detail: string }) {
  return (
    <div className="flex items-start justify-between gap-4 border-b border-white/[0.05] py-3 last:border-0">
      <div>
        <p className="text-sm text-slate-200">{label}</p>
        <p className="mt-1 break-all text-xs text-slate-500">{detail}</p>
      </div>
      <span className={`shrink-0 rounded-full px-2.5 py-1 text-[10px] font-medium ${available ? "bg-emerald-400/10 text-emerald-300" : "bg-rose-400/10 text-rose-300"}`}>
        {available ? "Available" : "Missing"}
      </span>
    </div>
  );
}

function SettingsPage() {
  const [settings, setSettings] = useState<SettingsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [lastChecked, setLastChecked] = useState<Date | null>(null);

  const loadSettings = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/api/settings`);
      if (!response.ok) throw new Error(`Settings request failed (${response.status})`);
      const data: SettingsResponse = await response.json();
      if (data.status !== "success") throw new Error("API returned an unsuccessful settings response");
      setSettings(data);
      setLastChecked(new Date());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load application settings");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let cancelled = false;

    const fetchSettings = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/api/settings`);
        if (!response.ok) throw new Error(`Settings request failed (${response.status})`);
        const data: SettingsResponse = await response.json();
        if (data.status !== "success") throw new Error("API returned an unsuccessful settings response");
        if (!cancelled) {
          setSettings(data);
          setLastChecked(new Date());
          setError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Could not load application settings");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    void fetchSettings();
    return () => { cancelled = true; };
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div><p className="text-[10px] font-semibold uppercase tracking-[0.24em] text-cyan-400">SYSTEM CONFIGURATION</p><h1 className="mt-2 text-2xl font-semibold text-white">Settings</h1><p className="mt-2 text-sm text-slate-400">Informacje o backendzie, środowisku obliczeniowym i zasobach projektu.</p></div>
        <button onClick={() => { setLoading(true); setError(null); void loadSettings(); }} disabled={loading} className="flex items-center gap-2 rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:bg-white/[0.04] disabled:opacity-50"><RefreshCw size={14} className={loading ? "animate-spin" : ""}/>Refresh status</button>
      </div>
      {error && <div className="rounded-xl border border-rose-400/20 bg-rose-400/5 p-4 text-sm text-rose-300">{error}. Sprawdź, czy backend został uruchomiony z plikiem main_experiments.py po dodaniu endpointu Settings.</div>}
      {loading && !settings ? <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-6 text-sm text-slate-400">Loading system information...</div> : settings && <>
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-4"><div className="flex items-center gap-2 text-xs text-slate-500"><Activity size={15} className="text-cyan-300"/>API status</div><p className="mt-3 text-xl font-semibold text-emerald-300">Connected</p><p className="mt-1 text-[11px] text-slate-500">{settings.application} · v{settings.api_version}</p></div>
          <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-4"><div className="flex items-center gap-2 text-xs text-slate-500"><Cpu size={15} className="text-cyan-300"/>Compute device</div><p className="mt-3 text-xl font-semibold text-white">{settings.compute_device}</p><p className="mt-1 text-[11px] text-slate-500">Wykryte przez backend PyTorch</p></div>
          <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-4"><div className="flex items-center gap-2 text-xs text-slate-500"><FileCode2 size={15} className="text-cyan-300"/>Python</div><p className="mt-3 text-xl font-semibold text-white">{settings.python_version}</p><p className="mt-1 text-[11px] text-slate-500">{settings.platform}</p></div>
          <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-4"><div className="flex items-center gap-2 text-xs text-slate-500"><BrainCircuit size={15} className="text-cyan-300"/>PyTorch</div><p className="mt-3 text-xl font-semibold text-white">{settings.torch_version ?? "Not available"}</p><p className="mt-1 text-[11px] text-slate-500">Wersja biblioteki załadowanej przez backend</p></div>
        </div>
        <div className="grid gap-5 xl:grid-cols-2">
          <section className="rounded-xl border border-white/[0.07] bg-[#101722] p-5"><h2 className="font-semibold text-white">API connection</h2><p className="mt-1 text-xs text-slate-500">Adres używany przez frontend do komunikacji z FastAPI.</p><div className="mt-4 rounded-lg border border-cyan-400/15 bg-cyan-400/[0.04] p-4"><p className="text-[10px] uppercase tracking-wider text-slate-500">API base URL</p><p className="mt-2 break-all font-mono text-sm text-cyan-300">{API_BASE_URL}</p><p className="mt-3 text-xs text-slate-400">Health endpoint: <span className="font-mono text-slate-300">/api/health</span></p><p className="mt-1 text-xs text-slate-400">Settings endpoint: <span className="font-mono text-slate-300">/api/settings</span></p></div><p className="mt-3 text-[11px] text-slate-600">Ostatnia kontrola: {lastChecked ? lastChecked.toLocaleString("pl-PL") : "—"}</p></section>
          <section className="rounded-xl border border-white/[0.07] bg-[#101722] p-5"><h2 className="font-semibold text-white">Dataset & storage</h2><p className="mt-1 text-xs text-slate-500">Dostępność lokalnych zasobów projektu.</p><div className="mt-3"><StatusRow label={settings.dataset.name} available={settings.dataset.available} detail={settings.dataset.directory}/><StatusRow label="SQLite experiment history" available={settings.experiments_database.exists} detail={settings.experiments_database.path}/></div></section>
        </div>
        <section className="rounded-xl border border-white/[0.07] bg-[#101722] p-5"><h2 className="font-semibold text-white">Model files</h2><p className="mt-1 text-xs text-slate-500">Status plików wag wykorzystywanych przez aplikację.</p><div className="mt-3">{settings.models.map((model) => <StatusRow key={model.name} label={model.name} available={model.available} detail={model.path}/>)}</div></section>
        <div className="flex items-start gap-3 rounded-lg border border-white/[0.06] bg-[#0b121d] p-4"><Info size={16} className="mt-0.5 shrink-0 text-cyan-300"/><p className="text-xs leading-5 text-slate-500">Ten panel ma charakter informacyjny. Nie zmienia konfiguracji Pythona, urządzenia obliczeniowego ani ścieżek plików. Statusy odzwierciedlają stan wykryty przez backend w chwili odświeżenia.</p></div>
      </>}
    </div>
  );
}

function ComingSoonPage({ page }: { page: Page }) {
  const details: Record<Page, { title: string; description: string }> = {
    Overview: { title: "Overview", description: "Dashboard projektu." },
    Models: { title: "Models", description: "Rejestr modeli." },
    "Attacks Lab": { title: "Attacks Lab", description: "Konfiguracja i uruchamianie ataków FGSM oraz PGD." },
    "Defense & Training": { title: "Defense & Training", description: "Konfiguracja treningu adversarialnego i podgląd historii treningu." },
    Evaluation: { title: "Evaluation", description: "Szczegółowa analiza skuteczności ataków i odporności modeli." },
    Experiments: { title: "Experiments", description: "Historia eksperymentów i zapisanych wyników." },
    Settings: { title: "Settings", description: "Ustawienia połączenia i konfiguracji aplikacji." },
  };
  const item = details[page];
  return (
    <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-8">
      <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-xl bg-cyan-400/10 text-cyan-300"><FlaskConical size={23} /></div>
      <h1 className="text-2xl font-semibold text-white">{item.title}</h1>
      <p className="mt-2 max-w-2xl text-sm text-slate-400">{item.description}</p>
      <div className="mt-6 flex items-start gap-3 rounded-lg border border-amber-400/15 bg-amber-400/[0.04] p-4">
        <Info className="mt-0.5 shrink-0 text-amber-300" size={17} />
        <p className="text-xs leading-5 text-slate-400">Widok nawigacji jest już podłączony. Funkcjonalność tej sekcji dodamy po przygotowaniu odpowiednich endpointów API, tak aby wszystkie działania korzystały z rzeczywistych modeli i danych projektu.</p>
      </div>
    </div>
  );
}

function footerSource(page: Page, testSamples: number) {
  if (page === "Defense & Training") return "Metrics: training and validation history";
  if (page === "Attacks Lab") return "Metrics: selected number of test samples";
  if (page === "Experiments") return "Metrics: saved Attacks Lab runs";
  if (page === "Settings") return "";
  return `Metrics: final test evaluation · ${testSamples.toLocaleString("en-US")} samples`;
}

function App() {
  const [apiStatus, setApiStatus] = useState<"checking" | "connected" | "disconnected">("checking");
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [metricsError, setMetricsError] = useState<string | null>(null);
  const [page, setPage] = useState<Page>("Overview");

  useEffect(() => {
    let isMounted = true;
    const loadDashboardData = async () => {
      try {
        const healthResponse = await fetch(`${API_BASE_URL}/api/health`);
        if (!healthResponse.ok) throw new Error("Backend health check failed");
        const healthData = await healthResponse.json();
        if (isMounted) setApiStatus(healthData.status === "healthy" ? "connected" : "disconnected");

        const metricsResponse = await fetch(`${API_BASE_URL}/api/metrics`);
        if (!metricsResponse.ok) throw new Error(`Metrics request failed (${metricsResponse.status})`);
        const metricsData: MetricsResponse = await metricsResponse.json();
        if (metricsData.status !== "success") throw new Error("API returned an unsuccessful metrics response");
        if (isMounted) {
          setMetrics(metricsData);
          setMetricsError(null);
        }
      } catch (error) {
        if (isMounted) {
          setApiStatus("disconnected");
          setMetricsError(error instanceof Error ? error.message : "Could not load experimental metrics");
        }
      }
    };
    loadDashboardData();
    return () => { isMounted = false; };
  }, []);

  const pageTitle = useMemo(() => page, [page]);

  return (
    <div className="flex min-h-screen bg-[#080d15] text-slate-200">
      <Sidebar apiStatus={apiStatus} page={page} onNavigate={setPage} />
      <main className="min-w-0 flex-1">
        <header className="flex h-20 items-center justify-between border-b border-white/[0.07] px-8">
          <div><p className="text-xs text-slate-500">Workspace / {pageTitle}</p><h2 className="mt-1 text-lg font-semibold text-white">{pageTitle === "Overview" ? "Dashboard" : pageTitle}</h2></div>
          <div className="flex items-center gap-4">
            <div className="hidden items-center gap-2 rounded-full border border-white/[0.08] bg-[#101722] px-3 py-2 sm:flex"><span className="h-2 w-2 rounded-full bg-cyan-400" /><span className="text-xs text-slate-400">{metrics?.dataset ?? "CIFAR-10"}</span><ChevronDown size={14} className="text-slate-500" /></div>
            <div className="flex h-9 w-9 items-center justify-center rounded-full border border-white/10 bg-[#172233] text-xs font-bold text-cyan-300">AI</div>
          </div>
        </header>

        <div className="mx-auto max-w-[1500px] space-y-7 p-8">
          {metricsError && <div className="rounded-xl border border-rose-400/20 bg-rose-400/5 p-4 text-sm text-rose-300">{metricsError}. Sprawdź, czy FastAPI działa i czy pliki metryk znajdują się w results/metrics/.</div>}
          {!metrics && !metricsError && <div className="rounded-xl border border-white/[0.07] bg-[#101722] p-6 text-sm text-slate-400">Loading metrics from the research results...</div>}
          {metrics && (
            page === "Overview" ? <OverviewPage metrics={metrics} /> :
            page === "Models" ? <ModelsPage metrics={metrics} /> :
            page === "Attacks Lab" ? <AttacksLabPage /> :
            page === "Evaluation" ? <EvaluationPage metrics={metrics} /> :
            page === "Defense & Training" ? <DefenseTrainingPage /> :
            page === "Experiments" ? <ExperimentsPage /> :
            page === "Settings" ? <SettingsPage /> :
            <ComingSoonPage page={page} />
          )}
          {metrics && <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.07] py-5 text-[11px] text-slate-600"><span>Adversarial Lab · {metrics.dataset} Research Project</span><span>{footerSource(page, metrics.test_samples)}</span></footer>}
        </div>
      </main>
    </div>
  );
}

export default App;

