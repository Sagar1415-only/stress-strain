const loadingFactors = {
  Tensile: 1.0,
  Compression: 0.94,
  Bending: 1.18,
  Torsion: 0.72,
};

let model = null;

const form = document.querySelector("#controls");
const canvas = document.querySelector("#chart");
const ctx = canvas.getContext("2d");
const statusEl = document.querySelector("#status");

function numberFromForm(data, name) {
  return Number.parseFloat(data.get(name));
}

function collectInputs() {
  const data = new FormData(form);
  const input = {
    youngs_modulus_gpa: numberFromForm(data, "youngs_modulus_gpa"),
    yield_strength_mpa: numberFromForm(data, "yield_strength_mpa"),
    poisson_ratio: numberFromForm(data, "poisson_ratio"),
    force_kn: numberFromForm(data, "force_kn"),
    area_mm2: numberFromForm(data, "area_mm2"),
    constraint_factor: numberFromForm(data, "constraint_factor"),
    loading_type: data.get("loading_type"),
  };
  input.equivalent_applied_stress_mpa =
    (input.force_kn * 1000 / input.area_mm2) *
    input.constraint_factor *
    loadingFactors[input.loading_type];
  return input;
}

function buildFeatureVector(input) {
  const base = [
    input.youngs_modulus_gpa,
    input.yield_strength_mpa,
    input.poisson_ratio,
    input.force_kn,
    input.area_mm2,
    input.constraint_factor,
    input.equivalent_applied_stress_mpa,
  ];
  const loading = model.loading_types.map((name) => (name === input.loading_type ? 1 : 0));
  const interactions = [
    input.youngs_modulus_gpa * input.poisson_ratio,
    input.yield_strength_mpa / input.youngs_modulus_gpa,
    input.force_kn / input.area_mm2,
    input.constraint_factor * input.equivalent_applied_stress_mpa,
  ];
  return base.concat(loading, interactions);
}

function predictCurve(input) {
  const features = buildFeatureVector(input).map((value, i) => (value - model.x_mean[i]) / model.x_std[i]);
  const output = model.strain_grid.map((_, outputIndex) => {
    let scaled = model.weights[0][outputIndex];
    for (let i = 0; i < features.length; i += 1) {
      scaled += features[i] * model.weights[i + 1][outputIndex];
    }
    return Math.max(0, scaled * model.y_std[outputIndex] + model.y_mean[outputIndex]);
  });
  return output;
}

function referenceCurve(input) {
  const elasticModulus = input.youngs_modulus_gpa * 1000;
  const yieldStrain = input.yield_strength_mpa / elasticModulus;
  const loadStress = input.equivalent_applied_stress_mpa;
  const maxStress = Math.max(input.yield_strength_mpa * 0.45, loadStress);
  const utilization = Math.min(Math.max(maxStress / input.yield_strength_mpa, 0.35), 2.8);
  const nonlinearBoost = 1 + 0.08 * (input.constraint_factor - 1) + 0.05 * (utilization - 1);
  const hardeningExponent = 0.32 + (0.35 - input.poisson_ratio) * 0.6;
  const softeningStart = 0.055 + 0.018 * Math.min(Math.max(1 - utilization / 2.8, 0), 1);

  return model.strain_grid.map((strain) => {
    const elastic = elasticModulus * strain;
    const plasticStrain = Math.max(strain - yieldStrain, 0);
    const hardening = input.yield_strength_mpa + 820 * Math.pow(plasticStrain, hardeningExponent);
    const raw = strain <= yieldStrain ? elastic : hardening;
    const softening = strain > softeningStart
      ? 1 - 0.18 * (strain - softeningStart) / (model.strain_grid.at(-1) - softeningStart)
      : 1;
    return Math.max(raw * nonlinearBoost * softening, 0);
  });
}

function drawCurve(predicted, reference) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(640, Math.floor(rect.width * dpr));
  canvas.height = Math.max(360, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const width = canvas.width / dpr;
  const height = canvas.height / dpr;
  const pad = { left: 62, right: 24, top: 24, bottom: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const maxStress = Math.max(...predicted, ...reference) * 1.12;
  const maxStrain = model.strain_grid.at(-1);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "#e5eaee";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#6a747c";
  ctx.font = "12px Segoe UI, Arial";
  for (let i = 0; i <= 5; i += 1) {
    const y = pad.top + (plotH * i) / 5;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    const label = Math.round(maxStress * (1 - i / 5));
    ctx.fillText(String(label), 12, y + 4);
  }

  function xScale(strain) {
    return pad.left + (strain / maxStrain) * plotW;
  }

  function yScale(stress) {
    return pad.top + plotH - (stress / maxStress) * plotH;
  }

  function line(values, color, dash = []) {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.setLineDash(dash);
    values.forEach((stress, i) => {
      const x = xScale(model.strain_grid[i]);
      const y = yScale(stress);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.strokeStyle = "#87929b";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, height - pad.bottom);
  ctx.lineTo(width - pad.right, height - pad.bottom);
  ctx.stroke();

  line(reference, "#c4463a", [8, 7]);
  line(predicted, "#0f8b8d");

  ctx.fillStyle = "#16202a";
  ctx.font = "13px Segoe UI, Arial";
  ctx.fillText("Stress (MPa)", 12, 20);
  ctx.fillText("Strain", width / 2 - 16, height - 18);

  ctx.fillStyle = "#0f8b8d";
  ctx.fillRect(width - 214, 25, 18, 4);
  ctx.fillStyle = "#16202a";
  ctx.fillText("ML prediction", width - 188, 31);
  ctx.strokeStyle = "#c4463a";
  ctx.setLineDash([8, 7]);
  ctx.beginPath();
  ctx.moveTo(width - 214, 52);
  ctx.lineTo(width - 196, 52);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillText("reference curve", width - 188, 56);
}

function update() {
  if (!model) return;
  const input = collectInputs();
  const predicted = predictCurve(input);
  const reference = referenceCurve(input);
  const peak = Math.max(...predicted);
  document.querySelector("#peakStress").textContent = peak.toFixed(0);
  statusEl.textContent = `Equivalent applied stress: ${input.equivalent_applied_stress_mpa.toFixed(1)} MPa`;
  drawCurve(predicted, reference);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  update();
});

form.addEventListener("input", () => update());
window.addEventListener("resize", () => update());

fetch("../assets/model.json")
  .then((response) => response.json())
  .then((loaded) => {
    model = loaded;
    document.querySelector("#mae").textContent = model.metrics.mae_mpa.toFixed(1);
    document.querySelector("#rmse").textContent = model.metrics.rmse_mpa.toFixed(1);
    document.querySelector("#r2").textContent = model.metrics.r2.toFixed(3);
    update();
  })
  .catch(() => {
    statusEl.textContent = "Model file missing. Run python src/train_model.py first.";
  });
