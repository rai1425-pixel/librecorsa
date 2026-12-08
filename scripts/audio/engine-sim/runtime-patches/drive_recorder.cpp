// Local tool: drives an Engine Simulator preset through its own gearbox and records the synthesizer output.
// Usage:
//   DriveRecorder --preset X.mr --runtime-root DIR --out file.wav --csv drive.csv [--volume 0.42]
//   DriveRecorder --preset X.mr --runtime-root DIR --out file.wav --pull-gear 2 --pull-from 3000 [--volume 0.42]
// CSV columns: t,rpm,throttle,gear,kmh (gear 1 = first). Writes a .rpm.csv trace beside the WAV.

#include "compiler.h"
#include "engine.h"
#include "exhaust_system.h"
#include "impulse_response.h"
#include "piston_engine_simulator.h"
#include "transmission.h"
#include "units.h"
#include "vehicle.h"
#include "wav_io.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Row { double t, rpm, throttle; int gear; double kmh; };

static std::vector<Row> readCsv(const fs::path &path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open csv");
    std::string line;
    std::getline(in, line);
    std::vector<Row> rows;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream s(line);
        Row r{}; char c;
        s >> r.t >> c >> r.rpm >> c >> r.throttle >> c >> r.gear >> c >> r.kmh;
        rows.push_back(r);
    }
    return rows;
}

class Rig {
public:
    Rig(Engine *engine, Vehicle *vehicle, Transmission *transmission, int sampleRate, double volume)
        : m_engine(engine), m_tx(transmission), m_vehicle(vehicle), m_sampleRate(sampleRate) {
        Simulator::Parameters p;
        p.systemType = Simulator::SystemType::NsvOptimized;
        p.audioSampleRate = sampleRate;
        p.audioBufferSize = 4096;
        p.synthesizerInputBufferSize = 16384;
        p.adaptiveAudioLatency = false;
        m_sim.initialize(p);
        m_sim.setSimulationFrequency(static_cast<int>(std::clamp(engine->getSimulationFrequency(), 5000.0, 24000.0)));
        m_sim.loadSimulation(engine, vehicle, transmission);
        m_sim.setFluidSimulationSteps(8);
        Synthesizer::AudioParameters a = m_sim.synthesizer().getAudioParameters();
        a.inputSampleNoise = static_cast<float>(engine->getInitialJitter());
        a.airNoise = static_cast<float>(engine->getInitialNoise());
        a.dF_F_mix = static_cast<float>(engine->getInitialHighFrequencyGain());
        a.levelerMaxGain = 1.0f;
        a.levelerMinGain = 1.0f;
        a.volume = static_cast<float>(volume);
        m_sim.synthesizer().setAudioParameters(a);
        for (int i = 0; i < engine->getExhaustSystemCount(); ++i) {
            ImpulseResponse *ir = engine->getExhaustSystem(i)->getImpulseResponse();
            const wav_io::Pcm16 imp = wav_io::readMono16(ir->getFilename());
            m_sim.synthesizer().initializeImpulseResponse(imp.samples.data(),
                static_cast<unsigned int>(imp.samples.size()), static_cast<float>(ir->getVolume()), i);
        }
        std::srand(1337);
        m_sim.startAudioRenderingThread();
        m_frame.resize(static_cast<size_t>(sampleRate / 10 + 64));
    }
    ~Rig() { m_sim.endAudioRenderingThread(); m_sim.destroy(); }

    // One step of dt seconds; appends audio when record is true.
    void step(double dt, bool record) {
        m_sim.startFrame(dt);
        while (m_sim.simulateStep()) { }
        m_sim.endFrame();
        m_sim.synthesizer().waitProcessed();
        const int read = m_sim.readAudioOutput(static_cast<int>(m_frame.size()), m_frame.data());
        if (record) audio.insert(audio.end(), m_frame.begin(), m_frame.begin() + read);
    }
    void throttle(double t) { m_engine->setSpeedControl(std::clamp(t, 0.0, 1.0)); }
    void ignition(bool on) { m_engine->getIgnitionModule()->m_enabled = on; }
    void starter(bool on) { m_sim.m_starterMotor.m_enabled = on; }
    void dyno(bool on, double rpm = 0.0) {
        m_sim.m_dyno.m_enabled = on;
        m_sim.m_dyno.m_hold = on;
        m_sim.m_dyno.m_rotationSpeed = units::rpm(std::max(0.0, rpm));
        m_sim.m_dyno.m_maxTorque = units::torque(50000, units::ft_lb);
    }
    void gear(int g) { m_tx->changeGear(g); }
    int gear() const { return m_tx->getGear(); }
    void clutch(double p) { m_tx->setClutchPressure(std::clamp(p, 0.0, 1.0)); }
    double rpm() const { return m_engine->getRpm(); }
    double kmh() const { return m_vehicle->getSpeed() * 3.6; }

    std::vector<int16_t> audio;

private:
    Engine *m_engine;
    Transmission *m_tx;
    Vehicle *m_vehicle;
    int m_sampleRate;
    PistonEngineSimulator m_sim;
    std::vector<int16_t> m_frame;
};

int main(int argc, char **argv) {
    try {
        fs::path preset, runtime, out, csv;
        double volume = 0.42; int pullGear = 0; double pullFrom = 3000;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() { if (i + 1 >= argc) throw std::runtime_error("missing value"); return std::string(argv[++i]); };
            if (a == "--preset") preset = next();
            else if (a == "--runtime-root") runtime = next();
            else if (a == "--out") out = next();
            else if (a == "--csv") csv = next();
            else if (a == "--volume") volume = std::atof(next().c_str());
            else if (a == "--pull-gear") pullGear = std::atoi(next().c_str());
            else if (a == "--pull-from") pullFrom = std::atof(next().c_str());
        }
        preset = fs::absolute(preset); runtime = fs::absolute(runtime); out = fs::absolute(out);
        if (!csv.empty()) csv = fs::absolute(csv);
        fs::current_path(runtime);
        const fs::path wrapper = runtime / "engine_audio_main.mr";
        {
            std::ofstream w(wrapper, std::ios::trunc);
            w << "import \"engine_sim.mr\"\nimport \"" << preset.generic_string() << "\"\nmain()\n";
        }
        es_script::Compiler compiler;
        compiler.initialize();
        if (!compiler.compile(wrapper.string())) throw std::runtime_error("preset compile failed");
        const es_script::Compiler::Output o = compiler.execute();
        compiler.destroy();
        if (!o.engine || !o.vehicle || !o.transmission) throw std::runtime_error("preset must set engine, vehicle and transmission");
        o.engine->calculateDisplacement();
        Rig rig(o.engine, o.vehicle, o.transmission, 48000, volume);
        const double redline = units::toRpm(o.engine->getRedline());

        // Start the engine in neutral (not recorded).
        const double dt = 0.01;
        // Same sequence as the bank generator: the starter turns the crank the right way (negative v_theta);
        // the dyno only ever holds the direction the crank already turns, so it must not start the engine.
        const double sdt = 0.02;
        rig.gear(-1); rig.clutch(0.0); rig.dyno(false);
        rig.throttle(0.0); rig.ignition(false); rig.starter(true);
        for (int i = 0; i < 28; ++i) rig.step(sdt, false);
        rig.throttle(0.08); rig.ignition(true);
        for (int i = 0; i < 73; ++i) rig.step(sdt, false);
        rig.starter(false); rig.throttle(0.0);
        for (int i = 0; i < 225; ++i) { rig.step(sdt, false); if (i % 50 == 0) std::cout << "  settle t=" << i * sdt << " rpm=" << rig.rpm() << "\n"; }
        std::cout << "IDLE_RPM=" << rig.rpm() << "\n";

        std::ofstream trace(fs::path(out).replace_extension(".rpm.csv"));
        trace << "t,csv_rpm,sim_rpm,csv_kmh,sim_kmh,gear,throttle\n";

        if (!csv.empty()) {
            const std::vector<Row> rows = readCsv(csv);
            int simGear = -1;            // engine-sim index; -1 neutral
            bool launched = false;
            double launchT = 0.0, shiftEnd = -1.0, cutEnd = -1.0;
            double maxSim = 0, maxCsv = 0;
            const double total = rows.back().t;
            size_t k = 0;
            for (double t = 0.0; t <= total; t += dt) {
                while (k + 1 < rows.size() && rows[k + 1].t <= t) ++k;
                const Row &r = rows[k];
                const int wanted = r.gear - 1;
                if (!launched) {
                    if (r.kmh > 0.5) { launched = true; launchT = t; simGear = wanted; rig.gear(simGear); }
                } else if (wanted != simGear) {
                    const bool up = wanted > simGear;
                    simGear = wanted; rig.gear(simGear);
                    shiftEnd = t + 0.06;
                    if (up) cutEnd = t + 0.06;
                }
                double clutch = 1.0;
                if (!launched) clutch = 0.0;
                else if (t - launchT < 0.5) clutch = (t - launchT) / 0.5;
                if (t < shiftEnd) clutch = 0.0;
                rig.clutch(clutch);
                rig.ignition(!(t < cutEnd));
                rig.throttle(r.throttle);
                // No brakes in Engine Simulator, and its car is lighter than the game's: whenever the sim
                // runs above the CSV rpm, the dyno holds the crank at the CSV rpm (it only ever brakes here),
                // so the car slows through the drivetrain the way the physics trace does. Off during shift dips.
                const bool brake = t >= shiftEnd && rig.rpm() > r.rpm + 150;
                rig.dyno(brake, r.rpm);
                rig.step(dt, true);
                maxSim = std::max(maxSim, rig.rpm()); maxCsv = std::max(maxCsv, r.rpm);
                trace << t << "," << r.rpm << "," << rig.rpm() << "," << r.kmh << "," << rig.kmh() << "," << r.gear << "," << r.throttle << "\n";
            }
            rig.dyno(false);
            std::cout << "MAX_RPM sim=" << maxSim << " csv=" << maxCsv << "\n";
        } else {
            // Pull: spin the car up in the requested gear to pullFrom with the dyno, then floor it.
            rig.gear(pullGear - 1); rig.clutch(1.0); rig.throttle(0.1);
            for (int i = 0; i < 600 && std::abs(rig.rpm() - pullFrom) > 30; ++i) { rig.dyno(true, pullFrom); rig.step(dt, false); }
            for (int i = 0; i < 50; ++i) { rig.dyno(true, pullFrom); rig.step(dt, false); }
            rig.dyno(false);
            std::cout << "PULL_START_RPM=" << rig.rpm() << " KMH=" << rig.kmh() << "\n";
            rig.throttle(1.0);
            double t = 0, limiterT = -1, maxSim = 0;
            while (t < 30.0) {
                rig.step(dt, true);
                maxSim = std::max(maxSim, rig.rpm());
                trace << t << ",," << rig.rpm() << ",," << rig.kmh() << "," << pullGear << ",1\n";
                if (limiterT < 0 && rig.rpm() >= redline + 100) limiterT = t;
                t += dt;
                if (limiterT >= 0 && t - limiterT >= 1.0) break;
            }
            std::cout << "PULL_MAX_RPM=" << maxSim << " limiter_at=" << limiterT << "s length=" << t << "s\n";
        }

        int peak = 0; size_t clipped = 0;
        for (int16_t s : rig.audio) { const int v = std::abs(static_cast<int>(s)); peak = std::max(peak, v); if (v >= 32767) ++clipped; }
        wav_io::writeMono16(out, 48000, rig.audio);
        std::cout << "WROTE=" << out.string() << " seconds=" << rig.audio.size() / 48000.0
                  << " peak_dbfs=" << 20 * std::log10(std::max(1, peak) / 32767.0) << " clipped=" << clipped << "\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
