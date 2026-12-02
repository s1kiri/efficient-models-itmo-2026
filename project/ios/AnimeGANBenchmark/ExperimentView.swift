import Charts
import SwiftUI
import UIKit

struct ExperimentView: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase
    @State private var repeats = 100
    @State private var completed = 0
    @State private var task: Task<Void, Never>?
    @State private var result: ExperimentRunner.Result?
    @State private var votes: [String: ExperimentVote] = [:]
    @State private var revealed = false
    @State private var status = "Готов к проверке"
    @State private var reports: [URL] = []
    @State private var saving = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Text("Paprika · FP32 и INT8 · CPU").font(.headline)
                    Text("Та же Paprika FP32/INT8, что на главном экране, 256×256. Здесь используются фиксированные тестовые кадры и по 5 прогревов на вариант.")
                        .font(.footnote).foregroundStyle(.secondary)
                    Picker("Замеров на вариант", selection: $repeats) {
                        Text("30").tag(30)
                        Text("60").tag(60)
                        Text("100").tag(100)
                    }
                    .pickerStyle(.segmented)
                    .disabled(task != nil || saving)
                    Text("Замеров на каждый вариант").font(.caption).foregroundStyle(.secondary)
                    if let task {
                        ProgressView(value: Double(completed), total: Double(repeats))
                        Button("Отменить") { task.cancel() }
                    } else {
                        Button("Проверить FP32 и INT8") { start() }
                            .buttonStyle(.borderedProminent)
                            .disabled(saving)
                    }
                    Text(status).foregroundStyle(.secondary)
                    if let result { results(result).disabled(task != nil || saving) }
                    if !reports.isEmpty { archive }
                }
                .padding()
            }
            .navigationTitle("Бенчмарк")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Готово") { task?.cancel(); dismiss() }
                }
            }
        }
        .task { refreshArchive() }
        .onChange(of: scenePhase) { _, phase in
            if phase != .active, let task {
                task.cancel()
                status = "Проверка прервана при уходе приложения с экрана."
            }
        }
        .onDisappear { task?.cancel() }
    }

    private func results(_ result: ExperimentRunner.Result) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Результаты").font(.title3.bold())
            Text("\(result.device) · \(result.buildConfiguration) · \(result.fp32.samplesMS.count) замеров")
                .font(.footnote)
            Text("FP32 · \(latency(result.fp32)) · \(size(result.manifest.fp32.bytes))")
            Text("INT8 · \(latency(result.int8)) · \(size(result.manifest.int8.bytes))")
            Text("Ускорение по p50 — \(result.fp32.p50MS / result.int8.p50MS, specifier: "%.2f")×").bold()
            Text("Размер уменьшился в \(Double(result.manifest.fp32.bytes) / Double(result.manifest.int8.bytes), specifier: "%.2f") раза")
            Text("INT8-свёрток — \(result.manifest.int8.int8Convolutions) из \(result.manifest.int8.xnnpackConvolutions)")
                .font(.footnote)
            latencyChart(result)
            if result.lowPowerMode {
                Text("Во время проверки был включён режим энергосбережения.").foregroundStyle(.orange)
            }
            if result.buildConfiguration != "Release" {
                Text("Сборка Debug. Для итоговых измерений выбери Release в схеме Xcode.").foregroundStyle(.orange)
            }
            if result.trace.contains(where: { $0.thermalBefore == "serious" || $0.thermalAfter == "serious" || $0.thermalBefore == "critical" || $0.thermalAfter == "critical" }) {
                Text("Телефон нагрелся до serious/critical. Этот прогон сохранён с отметкой о нагреве.").foregroundStyle(.orange)
            }
            DisclosureGroup("Профилирование по этапам") {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(["fp32", "int8"], id: \.self) { variant in
                        let entries = result.trace.filter { $0.variant == variant }
                        let loading = entries.first { $0.phase == "verify_and_load" }?.wallMS ?? 0
                        let first = entries.first { $0.phase == "warmup" }?.wallMS ?? 0
                        let measured = entries.filter { $0.phase == "inference" }
                        let cpu = measured.compactMap(\.processCPUTimeMS)
                        Text("\(variant.uppercased()) · проверка файла и загрузка \(loading, specifier: "%.0f") мс · первый forward \(first, specifier: "%.0f") мс")
                        if !cpu.isEmpty {
                            Text("CPU-время процесса за forward · \(cpu.reduce(0, +) / Double(cpu.count), specifier: "%.1f") мс в среднем")
                        }
                    }
                    if let memory = result.trace.compactMap(\.processFootprintBytes).max() {
                        Text("Максимум памяти среди снимков процесса · \(size(Int(memory)))")
                    }
                    Text("Тепловой режим · \(result.thermalBefore) → \(result.thermalAfter)")
                    Text("CPU-время суммируется по потокам. Память измерена для процесса с обеими моделями. В JSON и CSV есть запись каждого вызова. Метки FP32/INT8 forward доступны в Instruments.")
                        .foregroundStyle(.secondary)
                }
                .font(.footnote)
            }
            Text("Оценка качества").font(.title3.bold())
            Text("Выбери для каждого кадра более удачную стилизацию по деталям и артефактам. Обозначения A/B случайны.")
                .font(.footnote).foregroundStyle(.secondary)
            ForEach(result.pairs) { pair in
                VStack(alignment: .leading, spacing: 8) {
                    Text(pair.name).font(.headline)
                    preview(pair.input, "Исходник").frame(maxWidth: 150)
                    HStack(alignment: .top) {
                        preview(pair.first, revealed ? (pair.firstIsINT8 ? "A · INT8" : "A · FP32") : "A")
                        preview(pair.second, revealed ? (pair.firstIsINT8 ? "B · FP32" : "B · INT8") : "B")
                    }
                    if revealed {
                        Text("MAE · \(pair.quality.mae255, specifier: "%.2f") из 255")
                        if let psnr = pair.quality.psnrDB {
                            Text("PSNR к FP32 · \(psnr, specifier: "%.2f") дБ")
                        } else {
                            Text("Выходы совпадают после ограничения диапазона")
                        }
                    }
                    HStack {
                        ForEach(ExperimentVote.allCases, id: \.self) { vote in
                            Button(vote.title) { votes[pair.id] = vote }
                                .buttonStyle(.bordered)
                                .tint(votes[pair.id] == vote ? .accentColor : .secondary)
                                .disabled(revealed)
                        }
                    }
                }
            }
            if !revealed {
                Button("Раскрыть A/B и сохранить оценки") {
                    revealed = true
                    Task { await save(result) }
                }
                .disabled(votes.count != result.pairs.count)
            }
        }
    }

    private var archive: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Сохранённые проверки").font(.title3.bold())
            Text("Замеры сохраняются автоматически. Отправь JSON и CSV на Mac для отчёта.")
                .font(.footnote).foregroundStyle(.secondary)
            ForEach(reports, id: \.self) { url in
                VStack(alignment: .leading, spacing: 4) {
                    Text(String(url.deletingLastPathComponent().lastPathComponent.prefix(20)))
                        .font(.caption)
                    HStack {
                        ShareLink("JSON", item: url)
                        ShareLink("CSV", item: url.deletingLastPathComponent().appending(path: "measurements.csv"))
                    }
                }
            }
        }
    }

    private func latencyChart(_ result: ExperimentRunner.Result) -> some View {
        Chart {
            ForEach(result.fp32.samplesMS.indices, id: \.self) { index in
                LineMark(x: .value("Замер", index + 1), y: .value("Время", result.fp32.samplesMS[index]))
                    .foregroundStyle(by: .value("Модель", "FP32"))
            }
            ForEach(result.int8.samplesMS.indices, id: \.self) { index in
                LineMark(x: .value("Замер", index + 1), y: .value("Время", result.int8.samplesMS[index]))
                    .foregroundStyle(by: .value("Модель", "INT8"))
            }
        }
        .chartXAxisLabel("Номер замера")
        .chartYAxisLabel("мс")
        .frame(height: 190)
        .accessibilityLabel("Время каждого вызова FP32 и INT8 после прогрева")
    }

    private func preview(_ image: CGImage, _ title: String) -> some View {
        VStack(alignment: .leading) {
            Text(title).font(.caption)
            Image(decorative: image, scale: 1, orientation: .up).resizable().scaledToFit()
                .accessibilityLabel(title)
        }
    }

    private func latency(_ latency: ExperimentRunner.Latency) -> String {
        "p50 \(Int(latency.p50MS.rounded())) мс · p95 \(Int(latency.p95MS.rounded())) мс"
    }

    private func size(_ bytes: Int) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
    }

    private func start() {
        guard let resources = Bundle.main.resourceURL?.appending(path: "ExperimentResources", directoryHint: .isDirectory) else {
            status = ExperimentError.missing("ExperimentResources").localizedDescription
            return
        }
        let runs = repeats
        completed = 0
        status = "Проверка моделей, загрузка и прогрев…"
        task = Task { @MainActor in
            let previousIdleSetting = UIApplication.shared.isIdleTimerDisabled
            UIApplication.shared.isIdleTimerDisabled = true
            defer {
                UIApplication.shared.isIdleTimerDisabled = previousIdleSetting
                task = nil
            }
            do {
                let measured = try await ExperimentRunner().run(resources: resources, repeats: runs) { count in
                    await MainActor.run {
                        completed = count
                        if count > 0 {
                            status = count == runs ? "Оценка качества…" : "Замеры · \(count)/\(runs) пар"
                        }
                    }
                }
                try Task.checkCancellation()
                result = measured
                votes = [:]
                revealed = false
                await save(measured)
            } catch is CancellationError {
                status = "Проверка отменена."
            } catch {
                status = error.localizedDescription
            }
        }
    }

    @MainActor
    private func save(_ result: ExperimentRunner.Result) async {
        saving = true
        defer { saving = false }
        let currentVotes = votes
        let currentReveal = revealed
        do {
            _ = try await Task.detached(priority: .utility) {
                try ExperimentArchive.save(result, votes: currentVotes, revealed: currentReveal)
            }.value
            refreshArchive()
            status = currentReveal ? "Замеры и оценки сохранены." : "Замеры сохранены. Можно оценить качество A/B."
        } catch {
            status = "Не удалось сохранить отчёт · \(error.localizedDescription)"
        }
    }

    private func refreshArchive() {
        do { reports = try ExperimentArchive.reports() }
        catch { status = "Не удалось прочитать сохранённые проверки · \(error.localizedDescription)" }
    }
}
