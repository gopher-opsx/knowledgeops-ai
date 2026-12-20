# Linux disk usage investigation

## Identify the affected filesystem

Use `df -h` to check filesystem capacity and available space. Use
`df -i` to check inode usage when applications cannot create files
although disk capacity appears available.

## Investigate large directories

Use `du -x -h --max-depth=1 <directory>` to inspect directory sizes on
one filesystem. Start with the affected mount point and narrow down
the investigation. Access permissions can affect the results.

## Check deleted but open files

A deleted file can continue consuming space while a process holds it
open. If appropriate and authorized, use `lsof +L1` to investigate
open files with no remaining directory link. Do not terminate a
process without understanding its operational impact.

## Review retention policies

Check application logs, container storage and temporary files. Follow
the relevant retention and cleanup policy. Do not delete files simply
because they are large. Confirm ownership, recovery requirements and
whether a service still needs the data before taking action.
