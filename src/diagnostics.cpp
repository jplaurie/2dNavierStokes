#include "output.hpp"
#include "spectral.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace {
double waveNumber(const Parameters &parameters, std::size_t x, std::size_t y) {
    return std::hypot(waveNumberX(parameters, x), waveNumberY(parameters, y));
}
} // namespace

DiagnosticsSample evaluateDiagnostics(const Parameters &parameters, const SpectralField &vorticity,
                                      const SpectralField &nonlinearTerm) {
    const std::size_t bins = parameters.spectrumBins();
    DiagnosticsSample sample;
    sample.energySpectrum.resize(bins);
    sample.enstrophySpectrum.resize(bins);
    sample.energyFlux.resize(bins);
    sample.enstrophyFlux.resize(bins);
    std::vector<double> energyShell(bins), enstrophyShell(bins);
    const double binWidth = parameters.spectrumBinWidth();

    for (std::size_t y = 0; y < parameters.ny; ++y) {
        for (std::size_t x = 0; x < parameters.nxf(); ++x) {
            const double k = waveNumber(parameters, x, y);
            const double multiplicity = (x == 0 || x == parameters.nx / 2) ? 1.0 : 2.0;
            const std::size_t index = spectralIndex(x, y, parameters.nxf());
            const double w2 = std::norm(vorticity[index]);
            if (k > 0.0) {
                sample.energy += 0.5 * multiplicity * w2 / (k * k);
                sample.enstrophy += 0.5 * multiplicity * w2;
                const double k2 = k * k;
                double viscousDissipation = 0.0;
                double dragDissipation = 0.0;
                if (parameters.viscosity > 0.0)
                    viscousDissipation = multiplicity * parameters.viscosity *
                                         std::pow(k2, parameters.viscosityOrder) * w2;
                if (parameters.linearDrag > 0.0)
                    dragDissipation = multiplicity * parameters.linearDrag *
                                      std::pow(k2, parameters.dragOrder) * w2;
                sample.energyViscosity += viscousDissipation / k2;
                sample.energyDrag += dragDissipation / k2;
                sample.enstrophyViscosity += viscousDissipation;
                sample.enstrophyDrag += dragDissipation;
            }

            const std::size_t bin = static_cast<std::size_t>(k / binWidth);
            if (bin >= bins)
                throw std::logic_error("spectrum bin count is too small");
            const double halfMultiplicity = 0.5 * multiplicity;
            sample.enstrophySpectrum[bin] += halfMultiplicity * w2;
            if (k > 0.0)
                sample.energySpectrum[bin] += halfMultiplicity * w2 / (k * k);
            const double transfer =
                multiplicity * std::real(std::conj(vorticity[index]) * nonlinearTerm[index]);
            enstrophyShell[bin] += transfer;
            if (k > 0.0)
                energyShell[bin] += transfer / (k * k);
        }
    }

    double cumulativeEnergy = 0.0, cumulativeEnstrophy = 0.0;
    for (std::size_t i = bins; i-- > 0;) {
        cumulativeEnergy += energyShell[i];
        cumulativeEnstrophy += enstrophyShell[i];
        sample.energyFlux[i] = cumulativeEnergy;
        sample.enstrophyFlux[i] = cumulativeEnstrophy;
    }
    const auto finiteValues = [](const std::vector<double> &values) {
        return std::all_of(values.begin(), values.end(),
                           [](double value) { return std::isfinite(value); });
    };
    if (!std::isfinite(sample.energy) || !std::isfinite(sample.enstrophy) ||
        !std::isfinite(sample.energyViscosity) || !std::isfinite(sample.energyDrag) ||
        !std::isfinite(sample.enstrophyViscosity) || !std::isfinite(sample.enstrophyDrag) ||
        !finiteValues(sample.energySpectrum) || !finiteValues(sample.enstrophySpectrum) ||
        !finiteValues(sample.energyFlux) || !finiteValues(sample.enstrophyFlux))
        throw std::runtime_error(
            "diagnostics became non-finite; reduce the time step or coefficients");
    return sample;
}

void accumulateDiagnostics(const DiagnosticsSample &sample, DiagnosticSums &sampledSums) {
    if (sampledSums.count == std::numeric_limits<std::uint64_t>::max())
        throw std::runtime_error("diagnostic sample count would overflow");
    for (const auto [values, sums] :
         {std::pair{&sample.energySpectrum, &sampledSums.energySpectrum},
          std::pair{&sample.enstrophySpectrum, &sampledSums.enstrophySpectrum},
          std::pair{&sample.energyFlux, &sampledSums.energyFlux},
          std::pair{&sample.enstrophyFlux, &sampledSums.enstrophyFlux}}) {
        if (sampledSums.count == 0)
            sums->assign(values->size(), 0.0);
        if (sums->size() != values->size())
            throw std::runtime_error("invalid diagnostic average size");
        for (std::size_t i = 0; i < values->size(); ++i) {
            (*sums)[i] += (*values)[i];
            if (!std::isfinite((*sums)[i]))
                throw std::runtime_error("diagnostic average overflow");
        }
    }
    ++sampledSums.count;
}

void appendDiagnostics(const Parameters &parameters, double time, std::uint64_t frame,
                       const SpectralField &vorticity, const DiagnosticsSample &sample,
                       const DiagnosticSums &sampledSums,
                       const DiagnosticSums &segmentOutputSums) {
    const auto bins = parameters.spectrumBins();
    const double binWidth = parameters.spectrumBinWidth();
    if (sampledSums.count == 0 || segmentOutputSums.count == 0)
        throw std::runtime_error("cannot write diagnostics without samples");
    auto diagnostics = numericOutput(parameters.outputDirectory / "diagnostics.csv",
                                     std::ios::out | std::ios::app);
    diagnostics << time << ',' << frame << ',' << sample.energy << ',' << sample.enstrophy << ','
                << sample.energyDrag << ',' << sample.energyViscosity << ',' << sample.enstrophyDrag
                << ',' << sample.enstrophyViscosity << '\n';
    diagnostics.close();
    if (!diagnostics)
        throw std::runtime_error("failed while writing diagnostics.csv");
    auto spectra =
        numericOutput(parameters.outputDirectory / "spectra.csv", std::ios::out | std::ios::app);
    auto fluxes =
        numericOutput(parameters.outputDirectory / "fluxes.csv", std::ios::out | std::ios::app);
    const double segmentCount = static_cast<double>(segmentOutputSums.count);
    const double sampleCount = static_cast<double>(sampledSums.count);
    for (std::size_t i = 0; i < bins; ++i) {
        const double shellWavenumber = static_cast<double>(i) * binWidth;
        spectra << time << ',' << frame << ',' << shellWavenumber << ',' << sample.energySpectrum[i]
                << ',' << sample.enstrophySpectrum[i] << ','
                << segmentOutputSums.energySpectrum[i] / segmentCount << ','
                << segmentOutputSums.enstrophySpectrum[i] / segmentCount << ','
                << sampledSums.energySpectrum[i] / sampleCount << ','
                << sampledSums.enstrophySpectrum[i] / sampleCount << '\n';
        fluxes << time << ',' << frame << ',' << shellWavenumber << ',' << sample.energyFlux[i]
               << ',' << sample.enstrophyFlux[i] << ','
               << segmentOutputSums.energyFlux[i] / segmentCount << ','
               << segmentOutputSums.enstrophyFlux[i] / segmentCount << ','
               << sampledSums.energyFlux[i] / sampleCount << ','
               << sampledSums.enstrophyFlux[i] / sampleCount << '\n';
    }
    spectra.close();
    fluxes.close();
    if (!spectra || !fluxes)
        throw std::runtime_error("failed while writing spectra or fluxes CSV");
    if (parameters.writeModeDiagnostics) {
        auto modes =
            numericOutput(parameters.outputDirectory / "modes.csv", std::ios::out | std::ios::app);
        modes << time << ',' << frame;
        for (const auto [x, y] : {std::pair{1UL, 0UL}, std::pair{0UL, 1UL}, std::pair{1UL, 1UL},
                                  std::pair{2UL, 1UL}, std::pair{0UL, 3UL}}) {
            if (x >= parameters.nx / 2 || y >= parameters.ny / 2) {
                modes << ",,"; // This positive wave is outside the retained subspace.
            } else {
                const Complex value = vorticity[spectralIndex(x, y, parameters.nxf())];
                modes << ',' << value.real() << ',' << value.imag();
            }
        }
        modes << '\n';
        modes.close();
        if (!modes)
            throw std::runtime_error("failed while writing modes.csv");
    }
}

void writeForcingFiles(const Parameters &parameters, const std::vector<double> &amplitude,
                       std::size_t forcedModes, double energyInjectionCoefficient,
                       double enstrophyInjectionCoefficient) {
    {
        std::ofstream out(parameters.outputDirectory / "forcing_summary.csv", std::ios::trunc);
        if (!out)
            throw std::runtime_error("cannot write forcing_summary.csv");
        out << "enabled,profile,temporal_type,forced_modes,energy_injection_"
               "coefficient,"
               "enstrophy_injection_coefficient\n"
            << std::boolalpha << parameters.forcingEnabled << ','
            << forcingProfileName(parameters.forcingProfile) << ',';
        if (!parameters.forcingEnabled)
            out << "disabled";
        else if (parameters.forcingProfile == ForcingProfile::singleMode)
            out << "deterministic";
        else
            out << "stochastic";
        out << ',' << forcedModes << ',';
        if (parameters.usesStochasticForcing())
            out << std::setprecision(17) << energyInjectionCoefficient << ','
                << enstrophyInjectionCoefficient;
        else
            out << ',';
        out << '\n';
        out.close();
        if (!out)
            throw std::runtime_error("failed while writing forcing_summary.csv");
    }
    auto out = numericOutput(parameters.outputDirectory / "forcing_spectrum.csv");
    out << "kx,ky,amplitude,multiplicity\n";
    if (parameters.forcingEnabled) {
        for (std::size_t x = 0; x < parameters.nxf(); ++x) {
            const double kx = waveNumberX(parameters, x);
            const int multiplicity = (x == 0 || x == parameters.nx / 2) ? 1 : 2;
            for (std::size_t y = 0; y < parameters.ny; ++y) {
                const double ky = waveNumberY(parameters, y);
                out << kx << ',' << ky << ',' << amplitude[spectralIndex(x, y, parameters.nxf())]
                    << ',' << multiplicity << '\n';
            }
        }
    }
    out.close();
    if (!out)
        throw std::runtime_error("failed while writing forcing_spectrum.csv");
}
