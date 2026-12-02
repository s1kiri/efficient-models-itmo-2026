import SwiftUI

struct PhotoCropDraft: Identifiable {
    let id = UUID()
    let photo: CGImage
    var crop = ProbeFrame.Crop()
}

struct PhotoCropSheet: View {
    let draft: PhotoCropDraft
    let onApply: (CGImage, ProbeFrame.Crop) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var crop = ProbeFrame.Crop()
    @State private var error: String?
    @GestureState private var translation = CGSize.zero

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                GeometryReader { geometry in
                    let size = fittedSize(in: geometry.size)
                    let selection = crop.rect(in: size, offset: translation)
                    Image(decorative: draft.photo, scale: 1, orientation: .up)
                        .resizable()
                        .frame(width: size.width, height: size.height)
                        .overlay {
                            Path { path in
                                path.addRect(CGRect(origin: .zero, size: size))
                                path.addRect(selection)
                            }
                            .fill(.black.opacity(0.52), style: FillStyle(eoFill: true))
                            .allowsHitTesting(false)
                        }
                        .overlay {
                            Rectangle().strokeBorder(.white, lineWidth: 2)
                                .frame(width: selection.width, height: selection.height)
                                .position(x: selection.midX, y: selection.midY)
                                .allowsHitTesting(false)
                        }
                        .gesture(
                            DragGesture()
                                .updating($translation) { value, offset, _ in offset = value.translation }
                                .onEnded { value in crop.move(by: value.translation, in: size) }
                        )
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }

                Text("Перетащи рамку. Ползунок меняет размер квадрата.")
                    .font(.footnote).foregroundStyle(.secondary)
                Slider(value: $crop.zoom, in: 1...4) { Text("Масштаб") }
                    .onChange(of: crop.zoom) {
                        crop.move(by: .zero, in: CGSize(width: draft.photo.width, height: draft.photo.height))
                    }
                if let error { Text(error).foregroundStyle(.red) }
            }
            .padding()
            .navigationTitle("Кадр 256×256")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Отмена") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Готово") {
                        do {
                            onApply(try crop.image(from: draft.photo), crop)
                            dismiss()
                        } catch {
                            self.error = error.localizedDescription
                        }
                    }
                }
            }
        }
        .onAppear { crop = draft.crop }
    }

    private func fittedSize(in space: CGSize) -> CGSize {
        let width = CGFloat(draft.photo.width), height = CGFloat(draft.photo.height)
        let scale = min(space.width / width, space.height / height)
        return CGSize(width: width * scale, height: height * scale)
    }
}
