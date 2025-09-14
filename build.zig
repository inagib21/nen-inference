const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Shared modules
    const nen_format_mod = b.addModule("nenformat", .{ .root_source_file = b.path("../nen-format/src/lib.zig") });
    const nen_io_mod = b.addModule("nenio", .{ .root_source_file = b.path("../nen-io/src/lib.zig") });
    const nengpu_mod = b.addModule("nengpu", .{ .root_source_file = b.path("../nen-gpu/src/lib.zig") });

    // Add nen_inference executable
    const ninfer_mod = b.createModule(.{
        .root_source_file = b.path("src/nen_inference.zig"),
        .target = target,
        .optimize = optimize,
    });
    ninfer_mod.addImport("nengpu", nengpu_mod);
    ninfer_mod.addImport("nenformat", nen_format_mod);

    // Add model_adapter module
    const adapter_module = b.createModule(.{
        .root_source_file = b.path("src/model_adapter.zig"),
        .target = target,
        .optimize = optimize,
    });
    adapter_module.addImport("neninference", ninfer_mod);
    adapter_module.addImport("nenformat", nen_format_mod);
    adapter_module.addImport("nengpu", nengpu_mod);

    // Add generator module
    const generator_module = b.createModule(.{
        .root_source_file = b.path("src/generator.zig"),
        .target = target,
        .optimize = optimize,
    });
    generator_module.addImport("neninference", ninfer_mod);
    generator_module.addImport("neninference_adapter", adapter_module);
    generator_module.addImport("nenformat", nen_format_mod);
    generator_module.addImport("nengpu", nengpu_mod);

    const tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("src/model_adapter.zig"), .target = target, .optimize = optimize }) });
    tests.root_module.addImport("nenformat", nen_format_mod);
    tests.root_module.addImport("neninference", ninfer_mod);

    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run nen-inference tests (includes adapter)");
    test_step.dependOn(&run_tests.step);

    // Add examples
    // Add nen-inference executable
    const exe_main_mod = b.createModule(.{
        .root_source_file = b.path("examples/simple_inference.zig"),
        .target = target,
        .optimize = optimize,
    });
    exe_main_mod.addImport("neninference", ninfer_mod);
    exe_main_mod.addImport("neninference_adapter", adapter_module);
    exe_main_mod.addImport("nenformat", nen_format_mod);
    exe_main_mod.addImport("nengpu", nengpu_mod);
    exe_main_mod.addImport("nenio", nen_io_mod);
    exe_main_mod.addImport("generator", generator_module);

    const simple_inference_exe = b.addExecutable(.{
        .name = "simple-inference",
        .root_module = exe_main_mod,
    });

    const run_simple_inference = b.addRunArtifact(simple_inference_exe);
    const run_step = b.step("run-simple-inference", "Run the simple_inference example");
    run_step.dependOn(&run_simple_inference.step);

    // Add real model inference executable
    const real_inference_mod = b.createModule(.{
        .root_source_file = b.path("examples/real_model_inference.zig"),
        .target = target,
        .optimize = optimize,
    });

    real_inference_mod.addImport("nenformat", nen_format_mod);
    real_inference_mod.addImport("neninference", ninfer_mod);
    real_inference_mod.addImport("neninference_adapter", adapter_module);
    real_inference_mod.addImport("nenio", nen_io_mod);

    const real_inference_exe = b.addExecutable(.{
        .name = "real-model-inference",
        .root_module = real_inference_mod,
    });

    const run_real_inference = b.addRunArtifact(real_inference_exe);
    const run_real_step = b.step("run-real-inference", "Run the real model inference example");
    run_real_step.dependOn(&run_real_inference.step);

    // Add model loading test executable
    const test_loading_mod = b.createModule(.{
        .root_source_file = b.path("examples/test_model_loading.zig"),
        .target = target,
        .optimize = optimize,
    });

    test_loading_mod.addImport("nenformat", nen_format_mod);
    test_loading_mod.addImport("nenio", nen_io_mod);

    const test_loading_exe = b.addExecutable(.{
        .name = "test-model-loading",
        .root_module = test_loading_mod,
    });

    const run_test_loading = b.addRunArtifact(test_loading_exe);
    const run_test_step = b.step("test-model-loading", "Test loading the actual model file");
    run_test_step.dependOn(&run_test_loading.step);

    // Add conversational executable
    const conversational_mod = b.createModule(.{
        .root_source_file = b.path("examples/conversational_inference.zig"),
        .target = target,
        .optimize = optimize,
    });
    conversational_mod.addImport("neninference", ninfer_mod);
    conversational_mod.addImport("neninference_adapter", adapter_module);
    conversational_mod.addImport("nenformat", nen_format_mod);
    conversational_mod.addImport("nengpu", nengpu_mod);
    conversational_mod.addImport("nenio", nen_io_mod);
    conversational_mod.addImport("generator", generator_module);

    const conversational_exe = b.addExecutable(.{
        .name = "conversational-inference",
        .root_module = conversational_mod,
    });

    const run_conversational = b.addRunArtifact(conversational_exe);
    const run_conversational_step = b.step("run-conversational", "Run conversational AI with the DeepSeek model");
    run_conversational_step.dependOn(&run_conversational.step);

    // Add enhanced conversational executable
    const enhanced_conversational_mod = b.createModule(.{
        .root_source_file = b.path("examples/enhanced_conversation.zig"),
        .target = target,
        .optimize = optimize,
    });
    enhanced_conversational_mod.addImport("neninference", ninfer_mod);
    enhanced_conversational_mod.addImport("neninference_adapter", adapter_module);
    enhanced_conversational_mod.addImport("nenformat", nen_format_mod);
    enhanced_conversational_mod.addImport("nengpu", nengpu_mod);
    enhanced_conversational_mod.addImport("nenio", nen_io_mod);
    enhanced_conversational_mod.addImport("generator", generator_module);

    const enhanced_conversational_exe = b.addExecutable(.{
        .name = "enhanced-conversational",
        .root_module = enhanced_conversational_mod,
    });

    const run_enhanced_conversational = b.addRunArtifact(enhanced_conversational_exe);
    const run_enhanced_conversational_step = b.step("run-enhanced", "Run enhanced conversational AI with better responses");
    run_enhanced_conversational_step.dependOn(&run_enhanced_conversational.step);
}
