import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:http/http.dart' as http;
import 'package:flutter_tts/flutter_tts.dart';
import 'package:permission_handler/permission_handler.dart';
import 'dart:convert';
import 'dart:async';

const String apiBase = 'http://192.168.1.38:5000';

List<CameraDescription> cameras = [];

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  cameras = await availableCameras();
  runApp(const ISLApp());
}

class ISLApp extends StatelessWidget {
  const ISLApp({super.key});
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'ISL Gesture App',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF0E7C86)),
        useMaterial3: true,
      ),
      home: const HomeScreen(),
    );
  }
}

// ══════════════════════════════════════════════════════
// HOME SCREEN
// ══════════════════════════════════════════════════════
class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0D1B2A),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(24.0),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const SizedBox(height: 20),
              const Text('ISL Gesture',
                  style: TextStyle(color: Colors.white, fontSize: 36, fontWeight: FontWeight.bold)),
              const Text('Recognition App',
                  style: TextStyle(color: Color(0xFF0E7C86), fontSize: 36, fontWeight: FontWeight.bold)),
              const SizedBox(height: 8),
              const Text('Indian Sign Language — Bridge the communication gap',
                  style: TextStyle(color: Colors.white54, fontSize: 14)),
              const SizedBox(height: 40),
              _FeatureCard(
                icon: Icons.camera_alt_rounded,
                title: 'Gesture to Text & Speech',
                subtitle: 'Show hand gesture — get text and voice',
                color: const Color(0xFF0E7C86),
                onTap: () => Navigator.push(context,
                    MaterialPageRoute(builder: (_) => const GestureScreen())),
              ),
              const SizedBox(height: 16),
              _FeatureCard(
                icon: Icons.menu_book_rounded,
                title: 'Learn ISL',
                subtitle: 'Alphabets, Numbers & Basic Words',
                color: const Color(0xFF1A6B3C),
                onTap: () => Navigator.push(context,
                    MaterialPageRoute(builder: (_) => const LearningScreen())),
              ),
              const SizedBox(height: 16),
              _FeatureCard(
                icon: Icons.info_outline_rounded,
                title: 'About ISL',
                subtitle: 'Learn about Indian Sign Language',
                color: const Color(0xFF6B3A1F),
                onTap: () => Navigator.push(context,
                    MaterialPageRoute(builder: (_) => const AboutScreen())),
              ),
              const SizedBox(height: 16),
              _FeatureCard(
                icon: Icons.data_exploration_rounded,
                title: 'Collect Training Data',
                subtitle: 'Record gestures from phone camera',
                color: const Color(0xFF6B1F6B),
                onTap: () => Navigator.push(context,
                    MaterialPageRoute(builder: (_) => const CollectDataScreen())),
              ),
              const Spacer(),
              const Center(
                child: Text('Bridging communication for deaf & mute individuals',
                    textAlign: TextAlign.center,
                    style: TextStyle(color: Colors.white24, fontSize: 12)),
              ),
              const SizedBox(height: 10),
            ],
          ),
        ),
      ),
    );
  }
}

// ══════════════════════════════════════════════════════
// FEATURE CARD WIDGET
// ══════════════════════════════════════════════════════
class _FeatureCard extends StatelessWidget {
  final IconData icon;
  final String title;
  final String subtitle;
  final Color color;
  final VoidCallback onTap;

  const _FeatureCard({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.color,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.all(20),
        decoration: BoxDecoration(
          color: const Color(0xFF1A2A3A),
          borderRadius: BorderRadius.circular(16),
          border: Border.all(color: color.withValues(alpha: 0.4), width: 1.5),
        ),
        child: Row(
          children: [
            Container(
              padding: const EdgeInsets.all(14),
              decoration: BoxDecoration(
                color: color.withValues(alpha: 0.2),
                borderRadius: BorderRadius.circular(12),
              ),
              child: Icon(icon, color: color, size: 28),
            ),
            const SizedBox(width: 16),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(title,
                      style: const TextStyle(
                          color: Colors.white, fontSize: 18, fontWeight: FontWeight.bold)),
                  const SizedBox(height: 4),
                  Text(subtitle,
                      style: const TextStyle(color: Colors.white54, fontSize: 13)),
                ],
              ),
            ),
            Icon(Icons.arrow_forward_ios_rounded, color: color, size: 18),
          ],
        ),
      ),
    );
  }
}

// ══════════════════════════════════════════════════════
// GESTURE SCREEN
// ══════════════════════════════════════════════════════
class GestureScreen extends StatefulWidget {
  const GestureScreen({super.key});
  @override
  State<GestureScreen> createState() => _GestureScreenState();
}

class _GestureScreenState extends State<GestureScreen> {
  CameraController? _controller;
  final FlutterTts _tts = FlutterTts();
  bool _isProcessing = false;
  bool _speechEnabled = true;
  bool _cameraReady = false;
  String _prediction = 'Show your hand...';
  double _confidence = 0.0;
  String _lastSpoken = '';
  final List<String> _history = [];
  Timer? _timer;

  @override
  void initState() {
    super.initState();
    _initCamera();
    _initTts();
  }

  Future<void> _initTts() async {
    await _tts.setLanguage('en-IN');
    await _tts.setSpeechRate(0.5);
    await _tts.setVolume(1.0);
  }

  Future<void> _initCamera() async {
    final status = await Permission.camera.request();
    if (status != PermissionStatus.granted) {
      setState(() => _prediction = 'Camera permission denied');
      return;
    }
    if (cameras.isEmpty) {
      setState(() => _prediction = 'No camera found');
      return;
    }
    final cam = cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
      orElse: () => cameras.first,
    );
    _controller = CameraController(
      cam,
      ResolutionPreset.medium,
      enableAudio: false,
    );
    await _controller!.initialize();
    if (mounted) {
      setState(() => _cameraReady = true);
      _timer = Timer.periodic(
        const Duration(milliseconds: 600),
        (_) => _captureAndPredict(),
      );
    }
  }

  Future<void> _captureAndPredict() async {
    if (_isProcessing ||
        _controller == null ||
        !_controller!.value.isInitialized) return;
    _isProcessing = true;
    try {
      final image = await _controller!.takePicture();
      final bytes = await image.readAsBytes();
      final base64Image = base64Encode(bytes);

      final response = await http
          .post(
            Uri.parse('$apiBase/predict'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({'image': base64Image}),
          )
          .timeout(const Duration(seconds: 4));

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        final prediction = data['prediction'] as String;
        final confidence = (data['confidence'] as num).toDouble();

        if (mounted) {
          setState(() {
            _prediction = prediction;
            _confidence = confidence;
          });

          if (_speechEnabled &&
              prediction != 'No hand detected' &&
              prediction != _lastSpoken &&
              confidence > 60) {
            _lastSpoken = prediction;
            if (!_history.contains(prediction)) {
              setState(() {
                _history.insert(0, prediction);
                if (_history.length > 10) _history.removeLast();
              });
            }
            await _tts.speak(prediction);
          }
        }
      }
    } catch (e) {
      if (mounted) setState(() => _prediction = 'API not reachable');
    } finally {
      _isProcessing = false;
    }
  }

  @override
  void dispose() {
    _timer?.cancel();
    _controller?.dispose();
    _tts.stop();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0D1B2A),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0D1B2A),
        title: const Text('Gesture Recognition',
            style: TextStyle(color: Colors.white)),
        iconTheme: const IconThemeData(color: Colors.white),
        actions: [
          IconButton(
            icon: Icon(
              _speechEnabled ? Icons.volume_up : Icons.volume_off,
              color: _speechEnabled ? const Color(0xFF0E7C86) : Colors.white38,
            ),
            onPressed: () => setState(() {
              _speechEnabled = !_speechEnabled;
              if (!_speechEnabled) _tts.stop();
            }),
          )
        ],
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          children: [
            Container(
              height: 300,
              width: double.infinity,
              decoration: BoxDecoration(
                color: const Color(0xFF1A2A3A),
                borderRadius: BorderRadius.circular(20),
                border: Border.all(
                  color: const Color(0xFF0E7C86).withValues(alpha: 0.5),
                  width: 2,
                ),
              ),
              child: ClipRRect(
                borderRadius: BorderRadius.circular(18),
                child: _cameraReady && _controller != null
                    ? CameraPreview(_controller!)
                    : const Center(
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            CircularProgressIndicator(color: Color(0xFF0E7C86)),
                            SizedBox(height: 12),
                            Text('Starting camera...',
                                style: TextStyle(color: Colors.white54)),
                          ],
                        ),
                      ),
              ),
            ),
            const SizedBox(height: 16),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(20),
              decoration: BoxDecoration(
                color: const Color(0xFF1A2A3A),
                borderRadius: BorderRadius.circular(16),
                border: Border.all(
                    color: const Color(0xFF0E7C86).withValues(alpha: 0.4)),
              ),
              child: Column(
                children: [
                  const Text('Detected Gesture',
                      style: TextStyle(color: Colors.white54, fontSize: 13)),
                  const SizedBox(height: 8),
                  Text(_prediction,
                      style: const TextStyle(
                          color: Colors.white,
                          fontSize: 32,
                          fontWeight: FontWeight.bold)),
                  const SizedBox(height: 8),
                  LinearProgressIndicator(
                    value: _confidence / 100,
                    backgroundColor: Colors.white12,
                    color: const Color(0xFF0E7C86),
                  ),
                  const SizedBox(height: 4),
                  Text('Confidence: ${_confidence.toStringAsFixed(1)}%',
                      style: const TextStyle(color: Colors.white38, fontSize: 12)),
                ],
              ),
            ),
            const SizedBox(height: 16),
            SizedBox(
              width: double.infinity,
              height: 52,
              child: ElevatedButton.icon(
                onPressed: () => setState(() {
                  _speechEnabled = !_speechEnabled;
                  if (!_speechEnabled) _tts.stop();
                }),
                icon: Icon(_speechEnabled ? Icons.volume_up : Icons.volume_off),
                label: Text(_speechEnabled ? 'Speech ON' : 'Speech OFF'),
                style: ElevatedButton.styleFrom(
                  backgroundColor: _speechEnabled
                      ? const Color(0xFF0E7C86)
                      : const Color(0xFF1A2A3A),
                  foregroundColor: Colors.white,
                  shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12)),
                ),
              ),
            ),
            const SizedBox(height: 16),
            if (_history.isNotEmpty) ...[
              const Align(
                alignment: Alignment.centerLeft,
                child: Text('History',
                    style: TextStyle(color: Colors.white54, fontSize: 13)),
              ),
              const SizedBox(height: 8),
              Wrap(
                spacing: 8,
                runSpacing: 6,
                children: _history
                    .map((h) => Chip(
                          label: Text(h),
                          backgroundColor:
                              const Color(0xFF0E7C86).withValues(alpha: 0.2),
                          labelStyle: const TextStyle(color: Colors.white),
                        ))
                    .toList(),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

// ══════════════════════════════════════════════════════
// DATA COLLECTION SCREEN
// ══════════════════════════════════════════════════════
class CollectDataScreen extends StatefulWidget {
  const CollectDataScreen({super.key});
  @override
  State<CollectDataScreen> createState() => _CollectDataScreenState();
}

class _CollectDataScreenState extends State<CollectDataScreen> {
  CameraController? _controller;
  bool _cameraReady = false;
  bool _isCollecting = false;
  int _samplesCollected = 0;
  String _currentLabel = 'A';
  Timer? _timer;

  final List<String> _allLabels = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z',
    '0','1','2','3','4','5','6','7','8','9'
  ];

  @override
  void initState() {
    super.initState();
    _initCamera();
  }

  Future<void> _initCamera() async {
    final cam = cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
      orElse: () => cameras.first,
    );
    _controller = CameraController(
        cam, ResolutionPreset.medium, enableAudio: false);
    await _controller!.initialize();
    if (mounted) setState(() => _cameraReady = true);
  }

  Future<void> _collectSample() async {
    if (_controller == null || !_controller!.value.isInitialized) return;
    try {
      final image = await _controller!.takePicture();
      final bytes = await image.readAsBytes();
      final base64Image = base64Encode(bytes);

      final response = await http.post(
        Uri.parse('$apiBase/collect'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({
          'image': base64Image,
          'label': _currentLabel,
          'user_id': 'phone_user',
        }),
      ).timeout(const Duration(seconds: 4));

      final data = jsonDecode(response.body);
      if (data['status'] == 'saved') {
        setState(() => _samplesCollected++);
      }
    } catch (e) {
      // ignore
    }
  }

  void _startStop() {
    if (_isCollecting) {
      _timer?.cancel();
      setState(() => _isCollecting = false);
    } else {
      setState(() {
        _isCollecting = true;
        _samplesCollected = 0;
      });
      _timer = Timer.periodic(
        const Duration(milliseconds: 500),
        (_) => _collectSample(),
      );
    }
  }

  @override
  void dispose() {
    _timer?.cancel();
    _controller?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0D1B2A),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0D1B2A),
        title: const Text('Collect Training Data',
            style: TextStyle(color: Colors.white)),
        iconTheme: const IconThemeData(color: Colors.white),
      ),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          children: [
            Container(
              height: 280,
              width: double.infinity,
              decoration: BoxDecoration(
                color: const Color(0xFF1A2A3A),
                borderRadius: BorderRadius.circular(20),
                border: Border.all(
                    color: const Color(0xFF0E7C86).withValues(alpha: 0.5),
                    width: 2),
              ),
              child: ClipRRect(
                borderRadius: BorderRadius.circular(18),
                child: _cameraReady && _controller != null
                    ? CameraPreview(_controller!)
                    : const Center(
                        child: CircularProgressIndicator(
                            color: Color(0xFF0E7C86))),
              ),
            ),
            const SizedBox(height: 16),
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: const Color(0xFF1A2A3A),
                borderRadius: BorderRadius.circular(12),
              ),
              child: Column(
                children: [
                  const Text('Current Label',
                      style: TextStyle(color: Colors.white54, fontSize: 13)),
                  const SizedBox(height: 8),
                  Text(_currentLabel,
                      style: const TextStyle(
                          color: Colors.white,
                          fontSize: 48,
                          fontWeight: FontWeight.bold)),
                  const SizedBox(height: 8),
                  Text('Samples: $_samplesCollected',
                      style: const TextStyle(
                          color: Color(0xFF0E7C86), fontSize: 16)),
                  const SizedBox(height: 12),
                  DropdownButton<String>(
                    value: _currentLabel,
                    dropdownColor: const Color(0xFF1A2A3A),
                    style: const TextStyle(color: Colors.white, fontSize: 16),
                    items: _allLabels
                        .map((l) =>
                            DropdownMenuItem(value: l, child: Text(l)))
                        .toList(),
                    onChanged: (val) {
                      if (val != null) {
                        setState(() {
                          _currentLabel = val;
                          _samplesCollected = 0;
                        });
                      }
                    },
                  ),
                ],
              ),
            ),
            const SizedBox(height: 16),
            SizedBox(
              width: double.infinity,
              height: 52,
              child: ElevatedButton.icon(
                onPressed: _startStop,
                icon: Icon(
                    _isCollecting ? Icons.stop : Icons.fiber_manual_record),
                label: Text(
                    _isCollecting ? 'Stop Recording' : 'Start Recording'),
                style: ElevatedButton.styleFrom(
                  backgroundColor:
                      _isCollecting ? Colors.red : const Color(0xFF0E7C86),
                  foregroundColor: Colors.white,
                  shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12)),
                ),
              ),
            ),
            const SizedBox(height: 12),
            const Text(
              'Hold each gesture steady for 3-4 seconds\nCollect at least 50 samples per label',
              textAlign: TextAlign.center,
              style: TextStyle(color: Colors.white38, fontSize: 12),
            ),
          ],
        ),
      ),
    );
  }
}

// ══════════════════════════════════════════════════════
// LEARNING SCREEN
// ══════════════════════════════════════════════════════
class LearningScreen extends StatefulWidget {
  const LearningScreen({super.key});
  @override
  State<LearningScreen> createState() => _LearningScreenState();
}

class _LearningScreenState extends State<LearningScreen>
    with SingleTickerProviderStateMixin {
  late TabController _tabController;

  final List<String> _alphabets = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z'
  ];
  final List<String> _numbers = [
    '0','1','2','3','4','5','6','7','8','9'
  ];
  final List<Map<String, String>> _words = [
    {'label': 'HELLO',     'file': 'HELLO'},
    {'label': 'NO',        'file': 'NO'},
    {'label': 'PLEASE',    'file': 'PLEASE'},
    {'label': 'THANK YOU', 'file': 'THANKYOU'},
    {'label': 'YES',       'file': 'YES'},
  ];

  @override
  void initState() {
    super.initState();
    _tabController = TabController(length: 3, vsync: this);
  }

  @override
  void dispose() {
    _tabController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0D1B2A),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0D1B2A),
        title: const Text('Learn ISL', style: TextStyle(color: Colors.white)),
        iconTheme: const IconThemeData(color: Colors.white),
        bottom: TabBar(
          controller: _tabController,
          indicatorColor: const Color(0xFF0E7C86),
          labelColor: const Color(0xFF0E7C86),
          unselectedLabelColor: Colors.white38,
          tabs: const [
            Tab(text: 'Alphabets'),
            Tab(text: 'Numbers'),
            Tab(text: 'Words'),
          ],
        ),
      ),
      body: TabBarView(
        controller: _tabController,
        children: [
          _buildAlphabetGrid(),
          _buildNumberGrid(),
          _buildWordGrid(),
        ],
      ),
    );
  }

  Widget _buildAlphabetGrid() {
    return GridView.builder(
      padding: const EdgeInsets.all(16),
      gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
        crossAxisCount: 3,
        crossAxisSpacing: 12,
        mainAxisSpacing: 12,
        childAspectRatio: 0.85,
      ),
      itemCount: _alphabets.length,
      itemBuilder: (context, index) {
        final letter = _alphabets[index];
        return GestureDetector(
          onTap: () => _showDetail(context, letter,
              'assets/images/alphabets/$letter.png', const Color(0xFF0E7C86)),
          child: Container(
            decoration: BoxDecoration(
              color: const Color(0xFF1A2A3A),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(
                  color: const Color(0xFF0E7C86).withValues(alpha: 0.4)),
            ),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.all(8.0),
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(8),
                      child: Image.asset(
                        'assets/images/alphabets/$letter.png',
                        fit: BoxFit.cover,
                        errorBuilder: (c, e, s) => const Icon(
                            Icons.sign_language,
                            color: Color(0xFF0E7C86),
                            size: 40),
                      ),
                    ),
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.only(bottom: 8.0),
                  child: Text(letter,
                      style: const TextStyle(
                          color: Colors.white,
                          fontSize: 18,
                          fontWeight: FontWeight.bold)),
                ),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _buildNumberGrid() {
    return GridView.builder(
      padding: const EdgeInsets.all(16),
      gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
        crossAxisCount: 3,
        crossAxisSpacing: 12,
        mainAxisSpacing: 12,
        childAspectRatio: 0.85,
      ),
      itemCount: _numbers.length,
      itemBuilder: (context, index) {
        final number = _numbers[index];
        return GestureDetector(
          onTap: () => _showDetail(context, number,
              'assets/images/numbers/$number.png', const Color(0xFF1A6B3C)),
          child: Container(
            decoration: BoxDecoration(
              color: const Color(0xFF1A2A3A),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(
                  color: const Color(0xFF1A6B3C).withValues(alpha: 0.4)),
            ),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.all(8.0),
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(8),
                      child: Image.asset(
                        'assets/images/numbers/$number.png',
                        fit: BoxFit.cover,
                        errorBuilder: (c, e, s) => const Icon(
                            Icons.sign_language,
                            color: Color(0xFF1A6B3C),
                            size: 40),
                      ),
                    ),
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.only(bottom: 8.0),
                  child: Text(number,
                      style: const TextStyle(
                          color: Colors.white,
                          fontSize: 18,
                          fontWeight: FontWeight.bold)),
                ),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _buildWordGrid() {
    return GridView.builder(
      padding: const EdgeInsets.all(16),
      gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
        crossAxisCount: 2,
        crossAxisSpacing: 12,
        mainAxisSpacing: 12,
        childAspectRatio: 0.85,
      ),
      itemCount: _words.length,
      itemBuilder: (context, index) {
        final word = _words[index];
        return GestureDetector(
          onTap: () => _showDetail(
              context,
              word['label']!,
              'assets/images/words/${word['file']}.png',
              const Color(0xFF6B3A1F)),
          child: Container(
            decoration: BoxDecoration(
              color: const Color(0xFF1A2A3A),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(
                  color: const Color(0xFF6B3A1F).withValues(alpha: 0.4)),
            ),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.all(8.0),
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(8),
                      child: Image.asset(
                        'assets/images/words/${word['file']}.png',
                        fit: BoxFit.contain,
                        errorBuilder: (c, e, s) => const Icon(
                            Icons.sign_language,
                            color: Color(0xFF6B3A1F),
                            size: 40),
                      ),
                    ),
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.only(bottom: 8.0),
                  child: Text(word['label']!,
                      style: const TextStyle(
                          color: Colors.white,
                          fontSize: 16,
                          fontWeight: FontWeight.bold)),
                ),
              ],
            ),
          ),
        );
      },
    );
  }

  void _showDetail(
      BuildContext context, String label, String imagePath, Color color) {
    showDialog(
      context: context,
      builder: (_) => Dialog(
        backgroundColor: const Color(0xFF1A2A3A),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
        child: Padding(
          padding: const EdgeInsets.all(20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(label,
                  style: TextStyle(
                      color: color,
                      fontSize: 28,
                      fontWeight: FontWeight.bold)),
              const SizedBox(height: 16),
              ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: Image.asset(imagePath,
                    height: 250,
                    fit: BoxFit.contain,
                    errorBuilder: (c, e, s) => const Icon(
                        Icons.sign_language,
                        size: 100,
                        color: Colors.white38)),
              ),
              const SizedBox(height: 16),
              Text('ISL sign for "$label"',
                  style: const TextStyle(color: Colors.white54, fontSize: 14)),
              const SizedBox(height: 12),
              ElevatedButton(
                onPressed: () => Navigator.pop(context),
                style: ElevatedButton.styleFrom(
                  backgroundColor: color,
                  foregroundColor: Colors.white,
                  shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(10)),
                ),
                child: const Text('Close'),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

// ══════════════════════════════════════════════════════
// ABOUT SCREEN
// ══════════════════════════════════════════════════════
class AboutScreen extends StatelessWidget {
  const AboutScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0D1B2A),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0D1B2A),
        title: const Text('About ISL', style: TextStyle(color: Colors.white)),
        iconTheme: const IconThemeData(color: Colors.white),
      ),
      body: Padding(
        padding: const EdgeInsets.all(24.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Center(
                child: Icon(Icons.sign_language,
                    color: Color(0xFF0E7C86), size: 80)),
            const SizedBox(height: 24),
            const Text('Indian Sign Language',
                style: TextStyle(
                    color: Colors.white,
                    fontSize: 24,
                    fontWeight: FontWeight.bold)),
            const SizedBox(height: 16),
            _infoCard('What is ISL?',
                'Indian Sign Language is used by the deaf community in India. It has its own grammar and syntax different from spoken languages.'),
            const SizedBox(height: 12),
            _infoCard('Why this app?',
                'Over 63 lakh deaf individuals in India face communication barriers. This app bridges the gap using AI-powered gesture recognition.'),
            const SizedBox(height: 12),
            _infoCard('How it works?',
                'Uses MediaPipe to detect 21 hand landmarks, then a Random Forest ML model predicts the gesture in real-time with speech output.'),
          ],
        ),
      ),
    );
  }

  Widget _infoCard(String title, String content) {
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: const Color(0xFF1A2A3A),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
            color: const Color(0xFF0E7C86).withValues(alpha: 0.3)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(title,
              style: const TextStyle(
                  color: Color(0xFF0E7C86),
                  fontSize: 16,
                  fontWeight: FontWeight.bold)),
          const SizedBox(height: 8),
          Text(content,
              style: const TextStyle(
                  color: Colors.white70, fontSize: 14, height: 1.5)),
        ],
      ),
    );
  }
}