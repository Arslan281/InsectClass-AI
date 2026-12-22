import metrics from "../data/evaluation.json";
import Comparison from "./Comparison.jsx";
import TrainingAnalysis from "./TrainingAnalysis.jsx";
import {
    Activity,
    BrainCircuit,
    Database,
    GitCompareArrows,
    Layers3,
    Microscope
} from "lucide-react";

import {
    ResponsiveContainer,
    BarChart,
    Bar,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    Legend
} from "recharts";

const { single_layer: single, multilayer: multi, custom_cnn: cnn } = metrics;
const widths = multi.architecture?.widths ?? [256, 128];
const activation = multi.architecture?.activation === "gelu" ? "GELU" : "ReLU";
const transfer = cnn.architecture?.transfer;
const pct = value => (value * 100).toFixed(2) + "%";
const point = (model, m) => ({ model, accuracy: m.accuracy * 100, f1: m.f1 * 100 });
const comparison = [
    { model: "Original Single", accuracy: 22.51, f1: 18.45 },
    point("Single ANN", single),
    { model: "Original Multi", accuracy: 21.63, f1: 20.27 },
    point("MLP", multi),
    point("Custom CNN", cnn)
];

const validationHistory = [
    { model: "Original Single", accuracy: 22.85, f1: 19.53 },
    { model: "Improved Single", accuracy: 30.18, f1: 25.76 },
    { model: "Original Multi", accuracy: 22.43, f1: 21.31 },
    { model: "Multi · 4,500", accuracy: 24.46, f1: 23.34 },
    { model: "Multi · 15,662 + aug", accuracy: 27.42, f1: 26.22 },
    { model: "Multi · 256/128", accuracy: 42.25, f1: 37.09 },
    { model: "Improved Multi", accuracy: 43.83, f1: 40.35 },
    point("Single ANN", single.validation),
    point("MLP", multi.validation),
    point("CNN", cnn.validation)
];

const tooltipStyle = {
    backgroundColor: "#15231b",
    border: "1px solid #31563c",
    borderRadius: "10px",
    color: "#e7f5e9"
};

export default function DeveloperStudio() {
    return (
        <section className="secondary-page studio-page">
            <span className="eyebrow">NEURAL NETWORK RESEARCH</span>
            <h1>Developer Studio</h1>
            <p>
                Explore our feedforward and convolutional networks, training experiments,
                and evaluation results from the IP102 insect dataset.
            </p>

            <div className="metric-grid">
                <div className="metric-card">
                    <span>Single-Layer Test Accuracy</span>
                    <strong>{pct(single.accuracy)}</strong>
                    <small>7,841 unseen test images</small>
                </div>

                <div className="metric-card">
                    <span>Multilayer Test Macro F1</span>
                    <strong>{pct(multi.f1)}</strong>
                    <small>Average across 15 categories</small>
                </div>

                <div className="metric-card">
                    <span>Custom CNN Test Accuracy</span>
                    <strong>{pct(cnn.accuracy)}</strong>
                    <small>Validation-selected checkpoint</small>
                </div>
            </div>

            <div className="studio-section-heading">
                <div>
                    <span>01 / FINAL EVALUATION</span>
                    <h2>Test Performance</h2>
                    <p>
                        The CNN, improved ANNs and original ANN baselines were evaluated on the same
                        held-out test dataset containing 7,841 images.
                    </p>
                </div>
            </div>

            <Comparison />
            <div className="studio-chart-panel">
                <div className="studio-panel-title">
                    <GitCompareArrows size={20} />
                    <h3>Final Test Performance</h3>
                </div>

                <div className="studio-chart">
                    <ResponsiveContainer width="100%" height={310}>
                        <BarChart data={comparison} barGap={6}>
                            <CartesianGrid
                                stroke="#263b2e"
                                strokeDasharray="3 3"
                                vertical={false}
                            />

                            <XAxis
                                dataKey="model"
                                stroke="#88a994"
                                tickLine={false}
                                axisLine={false}
                            />

                            <YAxis
                                domain={[0, "auto"]}
                                stroke="#88a994"
                                tickLine={false}
                                axisLine={false}
                                unit="%"
                            />

                            <Tooltip
                                contentStyle={tooltipStyle}
                                formatter={(value) => `${value.toFixed(2)}%`}
                            />

                            <Legend />

                            <Bar
                                dataKey="accuracy"
                                name="Accuracy"
                                fill="#7ee7a6"
                                radius={[5, 5, 0, 0]}
                            />

                            <Bar
                                dataKey="f1"
                                name="Macro F1"
                                fill="#46a5a0"
                                radius={[5, 5, 0, 0]}
                            />
                        </BarChart>
                    </ResponsiveContainer>
                </div>
            </div>

            <div className="studio-section-heading">
                <div>
                    <span>02 / EXPERIMENT HISTORY</span>
                    <h2>Validation Experiments</h2>
                    <p>
                        Selected validation milestones from original and improved configurations;
                        these scores were used for model selection before the final test.
                    </p>
                </div>
            </div>

            <div className="studio-chart-panel">
                <div className="studio-panel-title">
                    <Activity size={20} />
                    <h3>Validation Accuracy and Macro F1</h3>
                </div>

                <div className="studio-chart">
                    <ResponsiveContainer width="100%" height={320}>
                        <BarChart data={validationHistory}>
                            <CartesianGrid
                                stroke="#263b2e"
                                strokeDasharray="3 3"
                                vertical={false}
                            />

                            <XAxis
                                dataKey="model"
                                stroke="#88a994"
                                tick={{ fontSize: 11 }}
                                tickLine={false}
                                axisLine={false}
                            />

                            <YAxis
                                domain={[0, "auto"]}
                                stroke="#88a994"
                                tickLine={false}
                                axisLine={false}
                                unit="%"
                            />

                            <Tooltip
                                contentStyle={tooltipStyle}
                                formatter={(value) => `${value.toFixed(2)}%`}
                            />

                            <Legend />

                            <Bar
                                dataKey="accuracy"
                                name="Accuracy"
                                fill="#7ee7a6"
                                radius={[5, 5, 0, 0]}
                            />

                            <Bar
                                dataKey="f1"
                                name="Macro F1"
                                fill="#46a5a0"
                                radius={[5, 5, 0, 0]}
                            />
                        </BarChart>
                    </ResponsiveContainer>
                </div>
            </div>

            <div className="studio-section-heading">
                <div>
                    <span>03 / ARCHITECTURE</span>
                    <h2>Neural Network Architecture</h2>
                    <p>Understand the structure of our three classifiers.</p>
                </div>
            </div>

            <div className="architecture-grid">
                <div className="architecture-card">
                    <div className="architecture-icon"><Layers3 size={25} /></div>
                    <h3>Custom CNN</h3>
                    <p>{transfer ? "A custom residual classifier uses ImageNet MobileNetV2 features. The insect screening gate is a separate model." : "Shared filters learn local patterns such as wing edges and markings."}</p>
                    <div className="architecture-flow">
                        <div>{transfer ? "64 x 64 RGB / resize to 128 x 128" : "64 x 64 RGB / horizontal flips"}</div>
                        <span>&darr;</span>
                        <div>{transfer ? "MobileNetV2 0.35 / blocks 13 and 16" : "Four convolutions with 16, 32, 64 and 96 filters"}</div>
                        <div>{transfer ? (cnn.architecture.fine_tuned ? "Fine-tuned blocks 15 and 16 / flips and translations" : "Frozen feature extractor / 4 x 4 x 304") : "BatchNorm / ReLU / max pooling"}</div>
                        <span>&darr;</span>
                        <div>{transfer ? "96-channel residual block / BatchNorm / GELU" : "Global average pooling / 96 features"}</div>
                        <div>{transfer ? "Global average pooling / Dropout(30%)" : "Dense(64) / ReLU / Dropout(35%)"}</div>
                        <div>Dense(15) / Softmax</div>
                    </div>
                    <div className="architecture-footer">
                        <span>Trainable Parameters</span>
                        <strong>{cnn?.trainable_parameters.toLocaleString("en-US") ?? "-"}</strong>
                    </div>
                </div>
                <div className="architecture-card">
                    <div className="architecture-icon">
                        <Layers3 size={25} />
                    </div>

                    <h3>Single-Layer ANN</h3>
                    <p>
                        One trainable layer maps fixed color, texture and edge features directly to 15 classes.
                    </p>

                    <div className="architecture-flow">
                        <div>Input: 64 × 64 × 3</div>
                        <span>↓</span>
                        <div>{single.input_size ?? 610} standardized features / Dropout({Math.round((single.architecture?.input_dropout ?? .08) * 100)}%)</div>
                        <span>↓</span>
                        <div>Dense(15): Softmax</div>
                    </div>

                    <div className="architecture-footer">
                        <span>Trainable Parameters</span>
                        <strong>{single.trainable_parameters.toLocaleString("en-US")}</strong>
                    </div>
                </div>

                <div className="architecture-card">
                    <div className="architecture-icon">
                        <BrainCircuit size={25} />
                    </div>

                    <h3>Improved Multilayer ANN</h3>
                    <p>
                        A feedforward network with {widths.length} hidden layers and {activation} activations.
                    </p>

                    <div className="architecture-flow">
                        <div>Input: 64 × 64 × 3</div>
                        <span>↓</span>
                        <div>Color, texture and edge features</div>
                        <span>↓</span>
                        <div>{multi.input_size ?? 610} standardized features / Dropout({Math.round((multi.architecture?.input_dropout ?? .08) * 100)}%)</div>
                        <span>↓</span>
                        {widths.map(width => (
                            <div key={width}>Dense({width}) / BatchNorm / {activation} / Dropout({Math.round((multi.architecture?.dropout ?? .35) * 100)}%)</div>
                        ))}
                        <span>↓</span>
                        <div>Dense(15): Softmax</div>
                    </div>

                    <div className="architecture-footer">
                        <span>Trainable Parameters</span>
                        <strong>{multi.trainable_parameters.toLocaleString("en-US")}</strong>
                    </div>
                </div>
            </div>

            <div className="studio-research-note">
                <Microscope size={21} />
                <div>
                    <h3>Research Observation</h3>
                    <p>
                        Test accuracy reached {pct(single.accuracy)} for the single-layer ANN,
                        {" "}{pct(multi.accuracy)} for the MLP and {pct(cnn.accuracy)} for the CNN.
                        Times cover fitting and validation. Shared feature extraction is excluded.
                        Their performance remains limited on difficult photographs;
                        predictions should not be treated as confirmed identification.
                    </p>
                </div>
            </div>

            <div className="studio-dataset-note">
                <Database size={17} />
                15 IP102 categories · 15,662 training images · 2,608 validation images · 7,841 test images.
            </div>
            <TrainingAnalysis />
        </section>
    );
}
