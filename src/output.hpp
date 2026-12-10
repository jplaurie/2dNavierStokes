#pragma once

#include "backend.hpp"
#include "fftw_utils.hpp"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

struct DiagnosticSums {
    std::vector<double> energySpectrum, enstrophySpectrum, energyFlux, enstrophyFlux;
    std::uint64_t count = 0;
};

struct DiagnosticsSample {
    double energy = 0.0, enstrophy = 0.0;
    double energyViscosity = 0.0, energyDrag = 0.0;
    double enstrophyViscosity = 0.0, enstrophyDrag = 0.0;
    std::vector<double> energySpectrum, enstrophySpectrum, energyFlux, enstrophyFlux;
};

struct RestartState {
    double time = 0.0;
    std::uint64_t frame = 0, completedSteps = 0;
    std::uint64_t randomSeed = 0;
    double averagingStartTime = 0.0;
    DiagnosticSums sampledSums;
    SpectralField vorticity;
    std::string randomEngineState, randomDistributionState;
    bool restarting = false;
};

std::ofstream numericOutput(const std::filesystem::path &path,
                            std::ios::openmode mode = std::ios::out);
std::filesystem::path vorticityPath(const Parameters &parameters, std::uint64_t frame);
std::filesystem::path hdf5VorticityPath(const Parameters &parameters, std::uint64_t frame);
std::filesystem::path checkpointPath(const Parameters &parameters, std::uint64_t frame);

// The metadata rename commits a frame. The journal permits rollback of CSV
// appends and uncommitted files after an exception or process interruption.
bool recoverOutputTransaction(const Parameters &parameters);
void beginOutputTransaction(const Parameters &parameters, std::uint64_t frame);
void finishOutputTransaction(const Parameters &parameters);
void writeRunRecords(const Parameters &parameters, const std::string &backend, double time,
                     std::uint64_t frame, const std::vector<double> &amplitude,
                     std::size_t forcedModes, double energyInjectionCoefficient,
                     double enstrophyInjectionCoefficient);

RestartState readRestart(const Parameters &parameters, BaseTransform &transform, bool isRoot);
void prepareOutputFiles(const Parameters &parameters, bool restarting, std::uint64_t restartFrame);
void writeVorticity(const Parameters &parameters, BaseTransform &transform,
                    const SpectralField &vorticity, double time, std::uint64_t frame);
DiagnosticsSample evaluateDiagnostics(const Parameters &parameters, const SpectralField &vorticity,
                                      const SpectralField &nonlinearTerm);
void accumulateDiagnostics(const DiagnosticsSample &sample, DiagnosticSums &sampledSums);
void appendDiagnostics(const Parameters &parameters, double time, std::uint64_t frame,
                       const SpectralField &vorticity, const DiagnosticsSample &sample,
                       const DiagnosticSums &sampledSums,
                       const DiagnosticSums &segmentOutputSums);
void writeRestart(const Parameters &parameters, const RestartState &state,
                  const std::string &randomEngineState, const std::string &randomDistributionState);
void writeForcingFiles(const Parameters &parameters, const std::vector<double> &amplitude,
                       std::size_t forcedModes, double energyInjectionCoefficient,
                       double enstrophyInjectionCoefficient);
