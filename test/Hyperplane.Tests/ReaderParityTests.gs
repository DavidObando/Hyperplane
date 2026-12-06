package Hyperplane.Tests

import Hyperplane.ReaderParity
import System
import Xunit

public class ReaderParityTests {
    @Fact
    public func DefaultsToExplicitCpu() {
        for args in[][]string{
            []string{"model", "head", "cases", "reference"},
            []string{"model", "head", "cases", "reference", "cpu"},
            []string{"model", "head", "cases", "reference", " CPU "}
        } {
            let device = ReaderParityArguments.Device(args)
            Assert.True(device.ExplicitConfiguration)
            Assert.Equal("cpu", device.Backend)
            Assert.Equal(0, device.GpuLayers)
            Assert.False(device.RequireGpu)
        }
    }

    @Fact
    public func SelectsExplicitGpuWithoutFallback() {
        let device = ReaderParityArguments.Device([]string{"model", "head", "cases", "reference", "Vulkan1"})
        Assert.True(device.ExplicitConfiguration)
        Assert.True(device.RequireGpu)
        Assert.Equal("Vulkan1", device.Device)
    }

    @Fact
    public func RejectsInvalidArguments() {
        Assert.Throws[ArgumentException](() -> ReaderParityArguments.Device([]string{"model"}))
        Assert.Throws[ArgumentException](
            () -> ReaderParityArguments.Device([]string{"model", "head", "cases", "reference", " "})
        )
        Assert.Throws[ArgumentException](
            () -> ReaderParityArguments.Device([]string{"model", "head", "cases", "reference", "cpu", "extra"})
        )
    }
}
