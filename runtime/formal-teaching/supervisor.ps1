$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$payload=$null;$job=$null;$worker=$null;$secretBytes=$null;$owned=$false;$disposed=$false;$inputReader=$null;$outputWriter=$null;$stdoutReader=$null;$stderrReader=$null
try {
 # Anonymous pipes carry strict UTF-8 independently of the Windows console codepage.
 $utf8=New-Object Text.UTF8Encoding($false,$true)
 $inputReader=[IO.StreamReader]::new([Console]::OpenStandardInput(),$utf8,$false,4096,$true)
 $outputWriter=[IO.StreamWriter]::new([Console]::OpenStandardOutput(),$utf8,4096,$true);$outputWriter.AutoFlush=$true
 Add-Type -TypeDefinition @'
using System;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using System.Runtime.InteropServices;
public sealed class FormalOwnedJob : IDisposable {
 [StructLayout(LayoutKind.Sequential)] struct BasicLimits { public long PerProcess,PerJob; public uint Flags; public UIntPtr Min,Max; public uint Active; public UIntPtr Affinity; public uint Priority,Scheduling; }
 [StructLayout(LayoutKind.Sequential)] struct IO { public ulong Read,Write,Other,ReadBytes,WriteBytes,OtherBytes; }
 [StructLayout(LayoutKind.Sequential)] struct Extended { public BasicLimits Basic; public IO Io; public UIntPtr ProcessMemory,JobMemory,PeakProcessMemory,PeakJobMemory; }
 [StructLayout(LayoutKind.Sequential)] struct Accounting { public long User,Kernel,PeriodUser,PeriodKernel; public uint Faults,Total,Active,Terminated; }
 [DllImport("kernel32.dll",CharSet=CharSet.Unicode,SetLastError=true)] static extern IntPtr CreateJobObject(IntPtr attr,string name);
 [DllImport("kernel32.dll",SetLastError=true)] static extern bool SetInformationJobObject(IntPtr job,int info,IntPtr data,uint size);
 [DllImport("kernel32.dll",SetLastError=true)] static extern bool QueryInformationJobObject(IntPtr job,int info,IntPtr data,uint size,IntPtr length);
 [DllImport("kernel32.dll",SetLastError=true)] static extern bool AssignProcessToJobObject(IntPtr job,IntPtr process);
 [DllImport("kernel32.dll",SetLastError=true)] static extern bool TerminateJobObject(IntPtr job,uint exitCode);
 [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
 IntPtr handle;
 public FormalOwnedJob(){handle=CreateJobObject(IntPtr.Zero,null);if(handle==IntPtr.Zero)throw new Exception("FPH_JOB_CREATE");var v=new Extended();v.Basic.Flags=0x2000;int n=Marshal.SizeOf(v);IntPtr p=Marshal.AllocHGlobal(n);try{Marshal.StructureToPtr(v,p,false);if(!SetInformationJobObject(handle,9,p,(uint)n))throw new Exception("FPH_JOB_LIMIT");}catch{CloseHandle(handle);handle=IntPtr.Zero;throw;}finally{Marshal.FreeHGlobal(p);}}
 public void Assign(IntPtr process){if(!AssignProcessToJobObject(handle,process))throw new Exception("FPH_JOB_ASSIGN");}
 public uint Active(){int n=Marshal.SizeOf(typeof(Accounting));IntPtr p=Marshal.AllocHGlobal(n);try{if(!QueryInformationJobObject(handle,1,p,(uint)n,IntPtr.Zero))throw new Exception("FPH_JOB_QUERY");return ((Accounting)Marshal.PtrToStructure(p,typeof(Accounting))).Active;}finally{Marshal.FreeHGlobal(p);}}
 public void Stop(){if(!TerminateJobObject(handle,1))throw new Exception("FPH_JOB_STOP");}
 public void Dispose(){if(handle!=IntPtr.Zero){CloseHandle(handle);handle=IntPtr.Zero;}}
 public static async Task<string> Read(TextReader reader,int cap){var text=new StringBuilder();var chars=new char[256];int n;try{while((n=await reader.ReadAsync(chars,0,chars.Length))>0){if(text.Length+n>cap)throw new Exception("FPH_PIPE_LIMIT");text.Append(chars,0,n);}return text.ToString();}finally{Array.Clear(chars,0,chars.Length);}}
}
'@
 $reading=[FormalOwnedJob]::Read($inputReader,524288)
 if(-not $reading.Wait(10000)-or $reading.IsFaulted){throw 'FPH_PIPE'}
 $payload=$reading.Result|ConvertFrom-Json
 $configStream=[IO.File]::OpenRead($payload.configPath)
 try{if($configStream.Length-lt1-or$configStream.Length-gt262144){throw 'FPH_CONFIG_LIMIT'};$configBytes=New-Object byte[] ([int]$configStream.Length);$offset=0;while($offset-lt$configBytes.Length){$n=$configStream.Read($configBytes,$offset,$configBytes.Length-$offset);if($n-eq0){throw 'FPH_CONFIG_READ'};$offset+=$n};if($configStream.ReadByte()-ne-1){throw 'FPH_CONFIG_CHANGED'}}finally{$configStream.Dispose()}
 $hasher=[Security.Cryptography.SHA256]::Create()
 try{$actual=([BitConverter]::ToString($hasher.ComputeHash($configBytes))).Replace('-','').ToLowerInvariant()}finally{$hasher.Dispose()}
 if($actual-cne$payload.configSha256){throw 'FPH_CONFIG_PIN'}
 $config=$utf8.GetString($configBytes)|ConvertFrom-Json
 function ParentAlive { $p=Get-Process -Id $payload.parent.pid -ErrorAction Stop; if(('windows-ticks-'+$p.StartTime.ToUniversalTime().Ticks)-cne$payload.parent.birthId){throw 'FPH_PARENT'} }
 ParentAlive
 $info=New-Object Diagnostics.ProcessStartInfo
 $info.FileName=$config.launcher.nodePath
 $entry=Join-Path $config.sourceRoot 'runtime/formal-teaching/bootstrap.mjs'
 if($entry.Contains('"')){throw 'FPH_PATH'}
 $info.Arguments='"'+$entry+'" --private-worker'
 $info.UseShellExecute=$false;$info.CreateNoWindow=$true
 $info.RedirectStandardInput=$true;$info.RedirectStandardOutput=$true;$info.RedirectStandardError=$true
 $info.StandardOutputEncoding=$utf8;$info.StandardErrorEncoding=$utf8
 $info.WorkingDirectory=$config.sourceRoot
 $keep=@{};foreach($name in @('SystemRoot','WINDIR','TEMP','TMP','TMPDIR','HOME','USERPROFILE')){if($info.EnvironmentVariables.ContainsKey($name)){$keep[$name]=$info.EnvironmentVariables[$name]}}
 $info.EnvironmentVariables.Clear();foreach($name in $keep.Keys){$info.EnvironmentVariables[$name]=$keep[$name]};$info.EnvironmentVariables['NODE_NO_WARNINGS']='1'
 $job=New-Object FormalOwnedJob;$worker=New-Object Diagnostics.Process;$worker.StartInfo=$info
 if(-not$worker.Start()){throw 'FPH_SPAWN'}
 $born=$worker.StartTime.ToUniversalTime().Ticks;$job.Assign($worker.Handle);$owned=$true
 $payload.owner=@{epoch=[Guid]::NewGuid().ToString();process=@{pid=$worker.Id;birthId=('windows-ticks-'+$born)};workers=@()}
 $ownerFile=Join-Path $config.controlRoot ('process-owner-'+$payload.owner.epoch+'.json')
 $ownerJson=@{version='FormalHostProcessOwner/0.1';action=$payload.action;configSha256=$payload.configSha256;worker=$payload.owner.process;launcher=$payload.parent;supervisor=@{pid=$PID;birthId=('windows-ticks-'+(Get-Process -Id $PID).StartTime.ToUniversalTime().Ticks)}}|ConvertTo-Json -Depth 8 -Compress
 $ownerBytes=[Text.Encoding]::UTF8.GetBytes($ownerJson);$ownerStream=[IO.File]::Open($ownerFile,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
 try{$ownerStream.Write($ownerBytes,0,$ownerBytes.Length);$ownerStream.Flush($true)}finally{$ownerStream.Dispose()}
 if([IO.File]::ReadAllText($ownerFile)-cne$ownerJson){throw 'FPH_OWNER_READBACK'}
 $payload.version='FormalHostPrivateBootstrap/0.1'
 $json=$payload|ConvertTo-Json -Depth 32 -Compress
 $secretBytes=(New-Object Text.UTF8Encoding($false,$true)).GetBytes($json);$json=$null
 if($secretBytes.Length-gt524288){throw 'FPH_PIPE'}
 # Process.StandardOutput's reader detects UTF-16/32 BOMs even with an explicit
 # UTF-8 encoding. Read its untouched byte stream with BOM detection disabled.
 $stdoutReader=[IO.StreamReader]::new($worker.StandardOutput.BaseStream,$utf8,$false,4096,$true)
 $stderrReader=[IO.StreamReader]::new($worker.StandardError.BaseStream,$utf8,$false,4096,$true)
 $output=[FormalOwnedJob]::Read($stdoutReader,1048576);$errors=[FormalOwnedJob]::Read($stderrReader,65536)
 $pipe=$worker.StandardInput.BaseStream;$writing=$pipe.WriteAsync($secretBytes,0,$secretBytes.Length)
 if(-not$writing.Wait(10000)-or$writing.IsFaulted){throw 'FPH_PIPE'}
 $pipe.Close();[Array]::Clear($secretBytes,0,$secretBytes.Length);$secretBytes=$null;$payload.keys=$null;$payload.credentials=$null
 $watch=[Diagnostics.Stopwatch]::StartNew()
 while(-not$worker.WaitForExit(25)){ParentAlive;if($watch.ElapsedMilliseconds-ge$config.launcher.timeoutMs-or$output.IsFaulted-or$errors.IsFaulted){throw 'FPH_WORKER_UNKNOWN'}}
 if(-not$output.Wait(5000)-or-not$errors.Wait(5000)-or$output.IsFaulted-or$errors.IsFaulted){throw 'FPH_PIPE'}
 if($worker.StartTime.ToUniversalTime().Ticks-ne$born){throw 'FPH_OWNER'}
 $exitCode=$worker.ExitCode;$childPid=$worker.Id;$worker.Dispose();$disposed=$true
 $watch.Restart();while($job.Active()-ne0-and$watch.ElapsedMilliseconds-lt5000){Start-Sleep -Milliseconds 20}
 if($job.Active()-ne0){throw 'FPH_OWNED_EXIT_UNKNOWN'}
 $result=$output.Result|ConvertFrom-Json
 $outputWriter.WriteLine((@{version='FormalHostSupervised/0.1';owner=@{pid=$childPid;birthId=('windows-ticks-'+$born)};allOwnedProcessesExited=$true;exitCode=$exitCode;result=$result}|ConvertTo-Json -Depth 48 -Compress))
 exit $exitCode
} catch {
 $failure='{"version":"FormalHostSupervisorFailure/0.1","status":"REFUSED_OR_UNKNOWN","code":"FPH_SUPERVISOR_UNKNOWN","automaticRetry":false,"resourcesReclaimed":false,"trainingReady":false}'
 if($null-ne$outputWriter){$outputWriter.WriteLine($failure)}else{[Console]::Out.WriteLine($failure)}
 exit 1
} finally {
 if($null-ne$secretBytes){[Array]::Clear($secretBytes,0,$secretBytes.Length)}
 if($null-ne$job){if($owned){try{if($job.Active()-ne0){$job.Stop()}}catch{}};$job.Dispose()}
 if($null-ne$worker-and-not$disposed){try{if(-not$worker.HasExited){$worker.Kill();$null=$worker.WaitForExit(5000)}}catch{};$worker.Dispose()}
 if($null-ne$payload){$payload.keys=$null;$payload.credentials=$null};$payload=$null
 if($null-ne$inputReader){$inputReader.Dispose()};if($null-ne$outputWriter){$outputWriter.Dispose()}
 if($null-ne$stdoutReader){$stdoutReader.Dispose()};if($null-ne$stderrReader){$stderrReader.Dispose()}
}
