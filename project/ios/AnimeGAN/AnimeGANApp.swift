import PhotosUI
import SwiftUI
import UIKit

@main
struct AnimeGANApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}

private enum DemoFrame: String, CaseIterable {
    case motorcycle, coffee

    var title: String {
        switch self {
        case .motorcycle: "Мотоцикл"
        case .coffee: "Кофе"
        }
    }

    var url: URL? {
        Bundle.main.url(forResource: rawValue, withExtension: "png", subdirectory: "ExperimentResources")
    }
}

private struct ContentView: View {
    private struct ImportedPhoto {
        let original: CGImage
        let image: CGImage
        let crop: ProbeFrame.Crop
    }

    private static let ready = "Paprika · XNNPACK CPU · 256×256"
    @State private var frame = DemoFrame.motorcycle
    @State private var runner = ProbeRunner()
    @State private var precision = PaprikaPrecision.int8
    @State private var photoSelection: PhotosPickerItem?
    @State private var importedPhoto: ImportedPhoto?
    @State private var cropDraft: PhotoCropDraft?
    @State private var mode = Variation.Mode.original
    @State private var strength = 0.65
    @State private var palette = Variation.Palette.random
    @State private var shape = Variation.Shape.random
    @State private var distortionStrength = 0.65
    @State private var history: [GenerationHistory.Entry] = []
    @State private var status = Self.ready
    @State private var running = false
    @State private var showingBenchmark = false

    private var busy: Bool { running || photoSelection != nil }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    PhotosPicker(selection: $photoSelection, matching: .images) {
                        Label("Выбрать фото", systemImage: "photo")
                    }
                    .disabled(busy)

                    if importedPhoto == nil {
                        Picker("Кадр", selection: $frame) {
                            ForEach(DemoFrame.allCases, id: \.self) { item in
                                Text(item.title).tag(item)
                            }
                        }
                        .pickerStyle(.segmented)
                        .disabled(busy)
                        .onChange(of: frame) { resetStatus() }
                    } else {
                        HStack {
                            Button("Кадрировать") {
                                if let importedPhoto {
                                    cropDraft = PhotoCropDraft(photo: importedPhoto.original, crop: importedPhoto.crop)
                                }
                            }
                            Button("К пресетам") {
                                importedPhoto = nil
                                resetStatus()
                            }
                        }
                        .disabled(busy)
                    }

                    if let importedPhoto {
                        preview(UIImage(cgImage: importedPhoto.image), label: "Выбранный кадр")
                    } else if let url = frame.url, let input = UIImage(contentsOfFile: url.path) {
                        preview(input, label: "Исходник")
                    }
                    Picker("Точность Paprika", selection: $precision) {
                        ForEach(PaprikaPrecision.allCases, id: \.self) { variant in
                            Text(variant.title).tag(variant)
                        }
                    }
                    .pickerStyle(.segmented)
                    .disabled(busy)
                    .onChange(of: precision) { resetStatus() }
                    variationControls
                    HStack {
                        Button("Стилизовать") { run(benchmark: false) }
                            .buttonStyle(.borderedProminent)
                        Button("Бенчмарк") { showingBenchmark = true }
                            .buttonStyle(.bordered)
                    }
                    .disabled(busy)
                    Button("Быстрый замер \(precision.title)") { run(benchmark: true) }
                        .font(.footnote)
                        .disabled(busy)
                    if busy { ProgressView() }
                    Text(status).foregroundStyle(.secondary)

                    if !history.isEmpty {
                        Text("Лента результатов").font(.title3.bold())
                        LazyVStack(alignment: .leading, spacing: 16) {
                            ForEach(history) { entry in
                                if let image = UIImage(contentsOfFile: entry.url.path) {
                                    let date = entry.createdAt.formatted(date: .abbreviated, time: .shortened)
                                    preview(image, label: "Paprika \(entry.precision.title) · \(entry.variation.title) · \(date)")
                                }
                            }
                        }
                    }
                }
                .padding()
                .frame(maxWidth: 480)
            }
            .navigationTitle("AnimeGANv2 Paprika")
        }
        .task(id: photoSelection) {
            if let photoSelection { await importPhoto(photoSelection) }
        }
        .task { await loadHistory() }
        .sheet(item: $cropDraft) { draft in
            PhotoCropSheet(draft: draft) { image, crop in
                importedPhoto = ImportedPhoto(original: draft.photo, image: image, crop: crop)
                resetStatus()
            }
        }
        .fullScreenCover(isPresented: $showingBenchmark) { ExperimentView() }
    }

    private var variationControls: some View {
        VStack(alignment: .leading, spacing: 8) {
            Picker("Режим", selection: $mode) {
                ForEach(Variation.Mode.allCases, id: \.self) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            if mode != .original {
                Picker("Палитра", selection: $palette) {
                    ForEach(Variation.Palette.allCases, id: \.self) { palette in
                        Text(palette.title).tag(palette)
                    }
                }
                .pickerStyle(.menu)
                strengthSlider("Сила цвета", value: $strength)
            }
            if mode == .grotesque {
                Picker("Форма", selection: $shape) {
                    ForEach(Variation.Shape.allCases, id: \.self) { shape in
                        Text(shape.title).tag(shape)
                    }
                }
                .pickerStyle(.segmented)
                strengthSlider("Сила деформации", value: $distortionStrength)
            }
        }
        .disabled(busy)
    }

    private func strengthSlider(_ title: String, value: Binding<Double>) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(title)
                Spacer()
                Text("\(Int((value.wrappedValue * 100).rounded()))%").monospacedDigit()
            }
            .font(.footnote)
            Slider(value: value, in: 0...1, step: 0.05) { Text(title) }
        }
    }

    private func preview(_ image: UIImage, label: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(label).font(.headline)
            Image(uiImage: image).resizable().scaledToFit().accessibilityLabel(label)
        }
    }

    private func resetStatus() {
        status = "\(Self.ready) · \(precision.title)"
    }

    @MainActor
    private func loadHistory() async {
        do {
            let saved = try await Task.detached { try GenerationHistory.load() }.value
            let current = Set(history.map(\.id))
            history.append(contentsOf: saved.filter { !current.contains($0.id) })
            history.sort { $0.createdAt > $1.createdAt }
        } catch {
            status = "Не удалось прочитать ленту: \(error.localizedDescription)"
        }
    }

    @MainActor
    private func importPhoto(_ item: PhotosPickerItem) async {
        defer { if photoSelection == item { photoSelection = nil } }
        status = "Загрузка фото…"
        do {
            guard let data = try await item.loadTransferable(type: Data.self) else {
                throw ProbeFrame.FrameError.invalidInput
            }
            let photo = try await Task.detached(priority: .userInitiated) {
                try ProbeFrame.orientedPhoto(from: data)
            }.value
            try Task.checkCancellation()
            cropDraft = PhotoCropDraft(photo: photo)
            resetStatus()
        } catch {
            if !Task.isCancelled { status = error.localizedDescription }
        }
    }

    private func run(benchmark: Bool) {
        let input: ProbeRunner.Input?
        if let importedPhoto {
            input = .photo(importedPhoto.image)
        } else {
            input = frame.url.map(ProbeRunner.Input.preset)
        }
        guard let resources = Bundle.main.resourceURL?.appending(path: "ExperimentResources", directoryHint: .isDirectory),
              let input else {
            status = "В сборке отсутствуют ресурсы Paprika или исходный кадр."
            return
        }
        let variation = mode == .original ? .original : Variation(
            mode: mode, strength: strength, palette: palette, shape: shape, distortionStrength: distortionStrength
        )
        let selectedPrecision = precision
        running = true
        status = benchmark
            ? "Бенчмарк: \(ProbeRunner.benchmarkWarmups) прогрева и \(ProbeRunner.benchmarkRuns) замеров…"
            : "Стилизация…"
        Task { @MainActor in
            defer { running = false }
            do {
                if benchmark {
                    let result = try await runner.benchmark(resources: resources, precision: selectedPrecision, input: input)
                    status = "Paprika \(selectedPrecision.title) · CPU · \(result.runs) прогонов без эффектов · p50 \(Int(result.medianMS.rounded())) мс · p90 \(Int(result.p90MS.rounded())) мс"
                } else {
                    let result = try await runner.run(resources: resources, precision: selectedPrecision, input: input, variation: variation)
                    let entry = try await Task.detached(priority: .userInitiated) {
                        try GenerationHistory.save(result.image, variation: variation, precision: selectedPrecision)
                    }.value
                    history.insert(entry, at: 0)
                    status = "Paprika \(selectedPrecision.title) · 256×256 · CPU \(Int(result.inferenceMS.rounded())) мс"
                    if let loadMS = result.loadMS {
                        status += " · проверка и загрузка \(Int(loadMS.rounded())) мс"
                    }
                }
            } catch {
                status = error.localizedDescription
            }
        }
    }
}
