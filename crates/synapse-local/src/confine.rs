//! Gives up the rights of this process, before it reads something that nobody has looked at yet.
//!
//! Afterwards it can read what it has open and write to its own output. It cannot write to any file,
//! start a program, make new code for itself, or use much memory. It could still reach the network, if
//! somebody took it over: Windows only takes that away from packaged programs.
//!
//! The `unsafe` code here is only calls to Windows.

use anyhow::Result;

#[cfg(windows)]
pub fn enter() -> Result<()> {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Security::{
        AdjustTokenPrivileges, SID, SID_AND_ATTRIBUTES, SID_IDENTIFIER_AUTHORITY,
        SetTokenInformation, TOKEN_ADJUST_DEFAULT, TOKEN_ADJUST_PRIVILEGES, TOKEN_MANDATORY_LABEL,
        TOKEN_QUERY, TokenIntegrityLevel,
    };
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
        JOB_OBJECT_LIMIT_PROCESS_MEMORY, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JobObjectExtendedLimitInformation, SetInformationJobObject,
    };
    use windows_sys::Win32::System::SystemServices::SE_GROUP_INTEGRITY;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, OpenProcessToken, ProcessDynamicCodePolicy, SetProcessMitigationPolicy,
    };

    /// Far more than a list of weights needs.
    const MEMORY: usize = 1 << 30;

    let done = |result: i32| -> Result<()> {
        match result {
            0 => Err(std::io::Error::last_os_error().into()),
            _ => Ok(()),
        }
    };
    // SAFETY: each call gets pointers to values of the type and size that it is told, and they
    // outlive the call. The handles are left open on purpose: the limits hold as long as the process.
    unsafe {
        let job = CreateJobObjectW(null(), null());
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        limits.BasicLimitInformation.LimitFlags =
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        limits.BasicLimitInformation.ActiveProcessLimit = 1;
        limits.ProcessMemoryLimit = MEMORY;
        done(SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&raw const limits).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        ))?;
        done(AssignProcessToJobObject(job, GetCurrentProcess()))?;

        // No new code: bit 0 of the policy.
        let no_new_code = 1u32;
        done(SetProcessMitigationPolicy(
            ProcessDynamicCodePolicy,
            (&raw const no_new_code).cast(),
            size_of::<u32>(),
        ))?;

        let mut token: HANDLE = null_mut();
        let access = TOKEN_ADJUST_DEFAULT | TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY;
        done(OpenProcessToken(
            GetCurrentProcess(),
            access,
            &raw mut token,
        ))?;
        done(AdjustTokenPrivileges(
            token,
            1,
            null(),
            0,
            null_mut(),
            null_mut(),
        ))?;
        // The lowest level of trust, S-1-16-0. Files that say nothing about it cannot be written.
        let mut nobody = SID {
            Revision: 1,
            SubAuthorityCount: 1,
            IdentifierAuthority: SID_IDENTIFIER_AUTHORITY {
                Value: [0, 0, 0, 0, 0, 16],
            },
            SubAuthority: [0],
        };
        let label = TOKEN_MANDATORY_LABEL {
            Label: SID_AND_ATTRIBUTES {
                Sid: (&raw mut nobody).cast::<c_void>(),
                Attributes: SE_GROUP_INTEGRITY as u32,
            },
        };
        done(SetTokenInformation(
            token,
            TokenIntegrityLevel,
            (&raw const label).cast(),
            size_of::<TOKEN_MANDATORY_LABEL>() as u32,
        ))?;
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn enter() -> Result<()> {
    anyhow::bail!("only done on Windows")
}
