import Darwin
import Foundation
import os

struct ExperimentTrace: Codable, Sendable {
    let phase: String
    let variant: String
    let sample: String?
    let iteration: Int?
    let orderInPair: Int?
    let wallMS: Double
    let processCPUTimeMS: Double?
    let processFootprintBytes: UInt64?
    let thermalBefore: String
    let thermalAfter: String
}

enum ExperimentProfile {
    static let signposter = OSSignposter(subsystem: "com.enn.AnimeGANProbe", category: .pointsOfInterest)

    static func measure<T>(
        _ name: StaticString, phase: String, variant: String,
        sample: String? = nil, iteration: Int? = nil, orderInPair: Int? = nil,
        operation: () throws -> T
    ) rethrows -> (T, ExperimentTrace) {
        let thermalBefore = thermalState()
        let cpuBefore = cpuTimeMS()
        let interval = signposter.beginInterval(name, id: signposter.makeSignpostID())
        defer { signposter.endInterval(name, interval) }
        let start = DispatchTime.now().uptimeNanoseconds
        let value = try operation()
        let wallMS = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
        let cpuAfter = cpuTimeMS()
        let cpuMS = cpuBefore.flatMap { before in cpuAfter.map { max(0, $0 - before) } }
        return (value, ExperimentTrace(
            phase: phase, variant: variant, sample: sample, iteration: iteration, orderInPair: orderInPair,
            wallMS: wallMS, processCPUTimeMS: cpuMS, processFootprintBytes: footprintBytes(),
            thermalBefore: thermalBefore, thermalAfter: thermalState()
        ))
    }

    static func thermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    private static func cpuTimeMS() -> Double? {
        var usage = rusage()
        guard getrusage(RUSAGE_SELF, &usage) == 0 else { return nil }
        return Double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) * 1_000
            + Double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1_000
    }

    private static func footprintBytes() -> UInt64? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? info.phys_footprint : nil
    }
}
