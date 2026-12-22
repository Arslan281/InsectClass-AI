import metrics from "../data/evaluation.json";

const labels = ["Accuracy", "Macro precision", "Macro recall", "Macro F1", "Trainable parameters", "Training time"];

function format(value, row) {
    if (row < 4) return value.toFixed(2) + "%";
    if (row === 4) return value.toLocaleString("en-US");
    return value.toFixed(1) + " s";
}

export default function Comparison() {
    const columns = [metrics.single_layer, metrics.multilayer, metrics.custom_cnn].map(m => [
        m.accuracy * 100, m.precision * 100, m.recall * 100, m.f1 * 100, m.trainable_parameters, m.train_seconds
    ]);

    return (
        <div className="about-table-scroll">
            <table className="about-results-table" aria-label="Final classifier comparison">
                <thead><tr><th>Metric</th><th>Single-Layer ANN</th><th>Multilayer ANN</th><th>Custom CNN</th></tr></thead>
                <tbody>
                    {labels.map((label, i) => (
                        <tr key={label}>
                            <td>{label}</td>
                            {columns.map((values, j) => <td key={j}>{format(values[i], i)}</td>)}
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );
}
